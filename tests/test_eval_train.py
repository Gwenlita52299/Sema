"""Pure parts of tools/eval_sema.py and tools/train_sft.py (no model, no browser)."""
import base64
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party/GameScaling"))
import eval_sema as ev  # noqa: E402
import sema_format as sf  # noqa: E402

gs_action = pytest.importorskip("gamescaling.action")


def _jpeg_b64(w=1280, h=720):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(b, "JPEG")
    return base64.b64encode(b.getvalue()).decode()


def test_data_url_resizes_to_480():
    from PIL import Image
    url = ev.data_url(_jpeg_b64())
    im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert im.size == (853, 480)


def test_messages_match_training_structure():
    s = {"role": "fb", "level": 5, "history": [{"image": "a.jpg", "extra": "", "action": "X", "msg": "POS 1,1"}],
         "current": {"image": "b.jpg", "extra": "Open tasks:\n#1 NEED red platform @1,1 (from Watergirl)"},
         "action": "Y", "msg": None}
    train_msgs, _ = sf.to_chat(s)
    hist = [{"url": "data:a", "extra": "", "action": "X", "msg": "POS 1,1"}]
    eval_msgs = ev.build_messages("fb", 5, hist, "data:b", s["current"]["extra"])
    assert [m["role"] for m in train_msgs] == [m["role"] for m in eval_msgs]
    assert train_msgs[0]["content"] == eval_msgs[0]["content"]
    assert train_msgs[2]["content"] == eval_msgs[2]["content"]                  # assistant history turn
    t_user, e_user = train_msgs[-1]["content"], eval_msgs[-1]["content"]
    assert [p["type"] for p in t_user] == ["text", "image", "text"]
    assert [p["type"] for p in e_user] == ["text", "image_url", "text"]
    assert t_user[0]["text"] == e_user[0]["text"] and t_user[2]["text"] == e_user[2]["text"]
    body = ev.request_body(eval_msgs, "/model", 1.0, 256)
    assert body["messages"][-1] == {"role": "assistant", "content": "<think>"} and body["continue_final_message"]


def test_slot_codes_and_role_mapping():
    a_wg = gs_action.parse_action("<think>\n\n</think>\n\n<|action_start|>0 0 0 ; W D ; D ;  ;  ;  ; A<|action_end|>")
    a_fb = gs_action.parse_action("<think>\n\n</think>\n\n<|action_start|>0 0 0 ; W ;  ;  ;  ;  ; <|action_end|>")
    codes = ev.slot_codes({"wg": a_wg, "fb": a_fb})
    assert codes[0] == {"KeyW", "KeyD", "ArrowUp"} and codes[1] == {"KeyD"} and codes[5] == {"KeyA"}
    bad = gs_action.parse_action("<think></think><|action_start|>5 0 0 ; S ; Up ;  ;  ;  ; <|action_end|>")
    assert ev.illegal_keys(bad) >= 3
    assert ev.slot_codes({"wg": bad})[0] == set()


def test_finish_text_and_outcome():
    assert ev.finish_text("\n\n</think>\n\n<|action_start|>0 0 0 ; ; ; ; ; ; ") .endswith("<|action_end|>")
    st = {"game_state": {"fireboy_distance_to_goal": 0.5, "watergirl_distance_to_goal": 0.2,
                         "player": {"alive": True}, "watergirl": {"alive": True}}, "terminal": {}}
    assert ev.outcome_of(st, None) == "success"
    st["game_state"]["watergirl_distance_to_goal"] = 50
    assert ev.outcome_of(st, None) is None
    st["game_state"]["player"]["alive"] = False
    assert ev.outcome_of(st, None) == "death"
    assert ev.outcome_of(None, "fireboy") == "death"


def test_noop_policy_round_trip_through_queue():
    pol = ev.NoopPolicy()
    msgs = ev.build_messages("wg", 1, [{"url": "u", "extra": "", "action": "A", "msg": None}] * 3, "u", "")
    text, _, err = pol(msgs)
    assert err is None and sf.extract_msg(text) == "POS 1,1: harness check"
    assert gs_action.parse_action(text).parsed


def test_summary_gate():
    eps = [{"level": lv, "outcome": "success" if lv <= 3 else "death", "steps": 100, "messages": {"POS": 1},
            "n_messages": 1} for lv in range(1, 9)]
    s = ev.summarize(eps)
    assert s["gate_levels_1_8_success"] == 0.375 and s["gate_pass"]
    s2 = ev.summarize(eps[:7])
    assert not s2["gate_pass"]                                          # all 8 levels must be evaluated


def test_weighted_loss_and_mask():
    torch = pytest.importorskip("torch")
    import train_sft
    logits = torch.zeros(3, 6)
    logits[0, 2] = 5.0
    tgt = torch.tensor([2, 3, 4])
    w = torch.tensor([1.0, 0.5, 0.0])
    mask = torch.tensor([[-1, -1], [3, 4], [-1, -1]])
    loss, ce = train_sft.weighted_loss(logits, tgt, w, mask)
    assert abs(ce[1].item() - torch.log(torch.tensor(2.0)).item()) < 1e-5     # softmax over 2 allowed ids
    assert abs(ce[2].item() - torch.log(torch.tensor(6.0)).item()) < 1e-5
    assert abs(loss.item() - (ce[0] + 0.5 * ce[1]).item() / 3) < 1e-6


def test_labeller_on_fake_tokenizer():
    import train_sft

    class Tok:
        """Character-level tokenizer with the special tags as single tokens."""
        specials = ["<|im_start|>", "<|im_end|>", "<|action_start|>", "<|action_end|>", "<think>", "</think>"]

        def __init__(self):
            chars = sorted(set(" \n\t;0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz#@,:.<>/|_"))
            self.vocab = self.specials + chars
            self.ix = {s: i for i, s in enumerate(self.vocab)}

        def __len__(self):
            return len(self.vocab)

        def encode(self, text, add_special_tokens=False):
            out, i = [], 0
            while i < len(text):
                for sp_ in self.specials:
                    if text.startswith(sp_, i):
                        out.append(self.ix[sp_])
                        i += len(sp_)
                        break
                else:
                    out.append(self.ix[text[i]])
                    i += 1
            return out

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.vocab[i] for i in ids)

        def convert_tokens_to_ids(self, t):
            return self.ix[t]

    for split_tags in (False, True):
        _check_labeller(train_sft, Tok, split_tags)


def _check_labeller(train_sft, Tok, split_tags):
    if split_tags:                                   # the real checkpoint: action tags are several plain tokens
        Tok.specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    tok = Tok()
    lab = train_sft.Labeller(tok, action_mask=True)
    target = sf.assistant_text("<|action_start|>0 0 0 ; D ; W D ;  ;  ;  ; <|action_end|>", "POS 1,2: here")
    ids = tok.encode("<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n" + target + "<|im_end|>\n")
    r = lab(ids, target, 1.0, 0.25)
    tgt = ids[r["t0"]:]
    a_char = tok.decode(tgt).find("<|action_start|>")
    a = next(j for j in range(len(tgt)) if len(tok.decode(tgt[:j + 1])) > a_char)
    assert tok.decode(tgt[a:]).startswith("<|action_start|>")
    assert set(r["weights"][:a]) == {1.0} and set(r["weights"][a:]) == {0.25}
    masked = [j for j, c in enumerate(r["allowed"]) if c]
    assert masked and tok.decode(tgt[:masked[-1] + 1]).endswith("<|action_end|>")
    assert not tok.decode(tgt[:masked[-1]]).endswith("<|action_end|>")
    assert tok.decode([tgt[masked[0]]]) == "\n"                              # right after </think>
    assert all(tok.ix["S"] not in c for c in r["allowed"] if c)
    # active mask covers <think> content and the 6 key slots, excluding <|action_start|>0 0 0 ; and <|action_end|>
    act_str = "".join(tok.decode([tgt[j]]) for j, ok in enumerate(r["active"]) if ok)
    assert "POS 1,2: here" in act_str and "W D" in act_str
    assert "action_start" not in act_str and "0 0 0" not in act_str and "action_end" not in act_str
    with pytest.raises(ValueError):
        lab(ids, target.replace("POS", "NEED"), 1.0, 1.0)


def test_messages_match_training_without_history_actions():
    act = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
    s = {"role": "wg", "level": 7, "hist_actions": "none",
         "history": [{"image": "a.jpg", "extra": "", "action": act, "msg": None},
                     {"image": "b.jpg", "extra": "", "action": act, "msg": "POS 2,0: here"}],
         "current": {"image": "c.jpg", "extra": ""}, "action": act, "msg": None}
    train_msgs, target = sf.to_chat(s)
    hist = [{"url": "data:a", "extra": "", "action": act, "msg": None},
            {"url": "data:b", "extra": "", "action": act, "msg": "POS 2,0: here"}]
    eval_msgs = ev.build_messages("wg", 7, hist, "data:c", "", hist_actions=False)
    assert train_msgs[2]["content"] == eval_msgs[2]["content"] == "<think>\n\n</think>"
    assert train_msgs[4]["content"] == eval_msgs[4]["content"] == "<think>\n<msg>POS 2,0: here</msg>\n</think>"
    assert "action_start" not in "".join(m["content"] for m in train_msgs if m["role"] == "assistant")
    assert target.endswith(act)                                  # the target still has the action
    # default rendering keeps the action (v1/v2 checkpoints)
    assert ev.build_messages("wg", 7, hist, "data:c", "")[2]["content"].endswith(act)


def test_parallel_merge_drops_episodes_with_a_dead_server():
    import eval_parallel as P
    assert P.invalid({"steps": 300, "errors": {"request": 600}})
    assert not P.invalid({"steps": 300, "errors": {"request": 3}})
    assert not P.invalid({"steps": 20, "errors": {}})


def test_trace_pos_and_save_jpeg(tmp_path):
    st = {"game_state": {"player": {"x": 416, "y": 860.55, "vx": -0.0, "vy": 0.0, "alive": True},
                         "watergirl": {"x": 812.4, "y": 477.0, "vx": 1.234, "vy": -3.0, "alive": False},
                         "fireboy_distance_to_goal": 40.274, "watergirl_distance_to_goal": 0.0}}
    p = ev.trace_pos(st)
    assert p["fb"] == {"x": 416, "y": 860.5, "vx": 0.0, "vy": 0.0, "alive": True, "cell": [3, 6]}
    assert p["wg"]["cell"] == [6, 3] and p["wg"]["alive"] is False and p["wg"]["vx"] == 1.23
    assert ev.trace_pos(None) == {} and ev.trace_pos({"game_state": {"player": {}}}) == {}
    gd = ev.trace_goal_dist(st)
    assert gd == {"fireboy_distance_to_goal": 40.27, "watergirl_distance_to_goal": 0.0}
    assert ev.trace_goal_dist({"game_state": {"watergirl_distance_to_goal": 0.996}}) == {"watergirl_distance_to_goal": 0.996}
    assert ev.trace_goal_dist(None) == {} and ev.trace_goal_dist({"game_state": {}}) == {}
    from PIL import Image
    ev.save_jpeg(_jpeg_b64(), tmp_path / "raw.jpg")                       # raw capture3 frame -> 480 px high
    ev.save_jpeg(ev.data_url(_jpeg_b64()), tmp_path / "url.jpg")          # what the agent was sent, as is
    assert Image.open(tmp_path / "raw.jpg").size == Image.open(tmp_path / "url.jpg").size == (853, 480)


def test_trace_flag_defaults_and_passthrough():
    assert ev.parse_args([]).trace == "basic"
    assert ev.parse_args(["--trace", "frames"]).trace == "frames"


def test_trace_msgs_renders_message_scene():
    import trace_msgs as tm
    act = "<|action_start|>0 0 0 ; W D ; W D ; ; ; ; A <|action_end|>"
    step = {"t": 8, "pos": {"wg": {"x": 832, "y": 861, "vx": 0, "vy": 0, "alive": True, "cell": [6, 6]},
                            "fb": {"x": 416, "y": 860, "vx": 0, "vy": 0, "alive": True, "cell": [3, 6]}},
            "mech": {"groups": {"0": 0, "3": 1}}, "dying": {},
            "wg": {"action": act, "msg": "NEED blue platform @4,6: stuck", "extra": "Tasks: none",
                   "text": "<think>\nblue blocks me <msg>NEED blue platform @4,6: stuck</msg>\n</think>\n\n" + act},
            "fb": {"action": act, "msg": None}}
    ep = {"level": 5, "episode": 0, "outcome": "timeout", "steps": 400, "n_messages": 1, "messages": {"NEED": 1},
          "queue_log": [{"t": 9, "from": "wg", "msg": "NEED blue platform @4,6: stuck", "event": "enqueued", "n": 1}],
          "steps_log": [step]}
    out = tm.messages(ep)
    assert "t=8   WG: NEED blue platform @4,6: stuck   [t9 enqueued #1]" in out     # queue t = delivery
    assert "cell 6,6" in out and "cell 3,6" in out and "groups on: 3" in out and "blue blocks me" in out
    assert tm.keys_of(act) == "WD WD . . . A"
    old = dict(ep, steps_log=[{"t": 8, "wg": {"action": act, "msg": "POS 1,1"}, "fb": {"action": act, "msg": None}}])
    assert "POS 1,1" in tm.messages(old) and "cell" not in tm.messages(old)   # pre-trace episodes still render
    assert "WD WD . . . A" in tm.timeline(ep, 0, 0)


def test_step1_eval_crop_compact_and_flags():
    from PIL import Image
    url = ev.data_url(_jpeg_b64(), height=sf.COMPACT_HEIGHT, crop=True)
    im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert im.size == (390, 288)
    act = "<|action_start|>0 0 0 ; D ; D ; D ; D ; D ; D<|action_end|>"
    s = {"role": "wg", "level": 5, "hist_actions": "none", "prompt_style": "compact",
         "history": [{"image": "a.jpg", "extra": "", "action": act, "msg": None}],
         "current": {"image": "b.jpg", "extra": ""}, "action": act, "msg": None}
    train_msgs, _ = sf.to_chat(s)
    eval_msgs = ev.build_messages("wg", 5, [{"url": "data:a", "extra": "", "action": act, "msg": None}],
                                  "data:b", "", hist_actions=False, prompt_style="compact")
    assert train_msgs[0]["content"] == eval_msgs[0]["content"]
    assert "Agent 0" in eval_msgs[0]["content"] and "F1-F12" not in eval_msgs[0]["content"]
    a = ev.parse_args(["--history", "1", "--image-height", "288", "--crop-viewport", "--prompt-style", "compact"])
    assert (a.history, a.image_height, a.crop_viewport, a.prompt_style) == (1, 288, True, "compact")


def test_step1_active_loss_norm_weight_repeat_and_batch_collate():
    torch = pytest.importorskip("torch")
    import train_sft
    # 1. active loss_norm skips deterministic single-candidate syntax tokens (mask_ids[:, 1] == -1)
    logits = torch.zeros(4, 6)
    tgt = torch.tensor([1, 2, 3, 4])
    w = torch.tensor([1.0, 1.0, 1.0, 1.0])
    # row 0: unmasked (active); row 1: 1 candidate (deterministic -> ce=0, inactive);
    # row 2: 2 candidates (active); row 3: 1 candidate (deterministic -> ce=0, inactive)
    mask = torch.tensor([[-1, -1], [2, -1], [3, 4], [4, -1]])
    loss_all, ce = train_sft.weighted_loss(logits, tgt, w, mask, loss_norm="all")
    loss_act, _ = train_sft.weighted_loss(logits, tgt, w, mask, loss_norm="active")
    assert abs(ce[1].item()) < 1e-6 and abs(ce[3].item()) < 1e-6
    assert abs(loss_act.item() - 2.0 * loss_all.item()) < 1e-5       # 2 active tokens out of 4 total

    # 2. repeat_mode="weight" keeps unique rows with normalized sample_w (mean == 1.0)
    rows = [{"id": "a", "repeat": 1}, {"id": "b", "repeat": 3}, {"id": "c", "repeat": 16}]
    weighted = train_sft.read_samples(Path("unused"), {"seed": 0, "repeat_mode": "weight"}, rows=rows)
    assert len(weighted) == 3
    assert abs(sum(r["sample_w"] for r in weighted) / 3 - 1.0) < 1e-6
    by_id = {r["id"]: r["sample_w"] for r in weighted}
    assert abs(by_id["c"] / by_id["a"] - 16.0) < 1e-6

    # 3. batch_loss with right-padded batch_size=2 matches the exact mean of bs=1 losses
    class DummyModel:
        def __call__(self, input_ids, attention_mask, logits_to_keep=None, use_cache=False):
            b, L = input_ids.shape
            # deterministic logits depending only on token id and position (unaffected by right padding)
            pos = torch.arange(L, dtype=torch.float32)[None, :, None]
            v = torch.arange(8, dtype=torch.float32)[None, None, :]
            out = (input_ids.float()[:, :, None] * 0.3 + pos * 0.1 - v * 0.2)
            if logits_to_keep is not None:
                out = out[:, -logits_to_keep:, :]
            return type("O", (), {"logits": out})()

    it1 = {"input_ids": torch.tensor([[1, 2, 3, 4, 5]]), "attention_mask": torch.ones(1, 5, dtype=torch.long),
           "target_ids": torch.tensor([4, 5]), "target_w": torch.tensor([1.0, 0.5]),
           "mask_ids": torch.tensor([[-1, -1], [4, 5]]), "t0": torch.tensor(3), "sample_w": torch.tensor(1.5)}
    it2 = {"input_ids": torch.tensor([[2, 3, 4, 5, 6, 7, 1, 2]]), "attention_mask": torch.ones(1, 8, dtype=torch.long),
           "target_ids": torch.tensor([7, 1, 2]), "target_w": torch.tensor([1.0, 1.0, 1.0]),
           "mask_ids": torch.tensor([[-1, -1], [1, -1], [1, 2]]), "t0": torch.tensor(5), "sample_w": torch.tensor(0.5)}
    m = DummyModel()
    l1 = train_sft.batch_loss(m, it1, loss_norm="active")
    l2 = train_sft.batch_loss(m, it2, loss_norm="active")
    batch = train_sft.make_collate(0)([it1, it2])
    lb = train_sft.batch_loss(m, batch, loss_norm="active")
    assert abs(lb.item() - 0.5 * (l1.item() + l2.item())) < 1e-6


def test_step2_labeller_cot_weight_preserves_msg_weight():
    import train_sft

    class Tok:
        specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        def __init__(self):
            chars = sorted(set(" \n\t;0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz#@,:.<>/|_:-?"))
            self.vocab = self.specials + chars
            self.ix = {s: i for i, s in enumerate(self.vocab)}
        def __len__(self): return len(self.vocab)
        def encode(self, text, add_special_tokens=False):
            out, i = [], 0
            while i < len(text):
                for sp_ in self.specials:
                    if text.startswith(sp_, i):
                        out.append(self.ix[sp_]); i += len(sp_); break
                else:
                    out.append(self.ix[text[i]]); i += 1
            return out
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.vocab[i] for i in ids)

    tok = Tok()
    lab = train_sft.Labeller(tok, action_mask=True)
    act = "<|action_start|>0 0 0 ; D ; W D ;  ;  ;  ; <|action_end|>"
    target = sf.assistant_text(act, "NEED blue platform @4,6: stuck", cot="wg@4,6 haz:R2 go:blocked")
    ids = tok.encode("<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n" + target + "<|im_end|>\n")
    r = lab(ids, target, w_msg=1.0, w_action=0.8, w_cot=0.4)
    tgt = ids[r["t0"]:]
    # CoT tokens get w_cot=0.4, <msg>...</msg> tokens get w_msg=1.0, action tokens get w_action=0.8
    cot_idx = [j for j in range(len(tgt)) if tok.decode(tgt[:j + 1]).endswith("haz:R2")][0]
    msg_idx = [j for j in range(len(tgt)) if tok.decode(tgt[:j + 1]).endswith("NEED")][0]
    act_idx = [j for j in range(len(tgt)) if tok.decode(tgt[:j + 1]).endswith("W D")][0]
    assert r["weights"][cot_idx] == 0.4
    assert r["weights"][msg_idx] == 1.0
    assert r["weights"][act_idx] == 0.8
    assert r["active"][cot_idx] and r["active"][msg_idx] and r["active"][act_idx]
