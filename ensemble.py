import json
import math
import os
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

VERTICALS = ["Goods", "Transport", "Realty", "Services"]
MAX_LEN = 512
MAX_SPAN = 24
TOP_POS = 30
LOG_FLOOR = -10.0
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"}

# 1. Поиск данных и логитов
def find_data_dir():
    needed = {"train.csv", "val.csv", "test.csv"}
    for cur, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if needed.issubset(set(files)):
            return cur
    raise FileNotFoundError("Не найдены train.csv, val.csv и test.csv. Положить их в папку проекта.")


def find_file(fname):
    for cur, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if fname in files:
            return os.path.join(cur, fname)
    return None


DATA_DIR = find_data_dir()
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
val = pd.read_csv(os.path.join(DATA_DIR, "val.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
id_col = "chat_id" if "chat_id" in test.columns else test.columns[0]
print(f"Данные: train={len(train)}, val={len(val)}, test={len(test)} | id_col={id_col}")

MODEL_SPECS = {
    "base":  ("rubert_base_logits.pt",         "DeepPavlov/rubert-base-cased"),
    "l_ep1": ("rubert_large_ep1_logits.pt",    "ai-forever/ruBert-large"),
    "l_ep2": ("rubert_large_ep2_logits.pt",    "ai-forever/ruBert-large"),
    "l_ep3": ("rubert_large_ep3_logits.pt",    "ai-forever/ruBert-large"),
    "r_ep1": ("ruroberta_large_ep1_logits.pt", "ai-forever/ruRoberta-large"),
    "r_ep2": ("ruroberta_large_ep2_logits.pt", "ai-forever/ruRoberta-large"),
    "r_ep3": ("ruroberta_large_ep3_logits.pt", "ai-forever/ruRoberta-large"),
}

available = {}
for key, (fname, mname) in MODEL_SPECS.items():
    p = find_file(fname)
    if p is not None:
        available[key] = (p, mname)
    else:
        print(f"  [!] Не найден: {fname}")

assert len(available) >= 2, (
    f"Найдено слишком мало файлов логитов ({list(available.keys())}). "
    "Положить *_logits.pt в папку проекта."
)
print(f"Найдено чекпоинтов ({len(available)}): {list(available.keys())}")


# 2. Выравнивание (1-в-1 с обучением)
def build_dialog_context(vertical, payload_str):
    msgs = json.loads(payload_str)
    parts = [f"Категория: {vertical}"]
    buyer_spans = []
    cur_len = len(parts[0])
    for m in msgs:
        text = str(m.get("text", ""))
        is_buyer = not bool(m.get("side", True))
        prefix = "\nПокупатель: " if is_buyer else "\nПродавец: "
        cur_len += len(prefix)
        start = cur_len
        end = cur_len + len(text)
        parts.append(prefix + text)
        cur_len = end
        if is_buyer:
            buyer_spans.append((start, end))
    return "".join(parts), buyer_spans


def find_target_in_buyer(context, buyer_spans, target):
    if not target or target == "NONE":
        return None
    strict_match = digit_match = any_match = None
    for b_start, b_end in buyer_spans:
        seg = context[b_start:b_end]
        pos = 0
        while True:
            idx = seg.find(target, pos)
            if idx == -1:
                break
            g_start = b_start + idx
            g_end = g_start + len(target)
            prev_ch = context[g_start - 1] if g_start > b_start else " "
            next_ch = context[g_end] if g_end < b_end else " "
            any_match = (g_start, g_end)
            if not prev_ch.isdigit() and not next_ch.isdigit():
                digit_match = (g_start, g_end)
                if not prev_ch.isalnum() and not next_ch.isalnum():
                    strict_match = (g_start, g_end)
            pos = idx + 1
    return strict_match or digit_match or any_match


def clean_span(text):
    text = text.strip()
    if text.endswith("?"):
        text = text.rstrip("?").strip()
    if not text or text == "NONE" or "\n" in text or "\r" in text:
        return ""
    return text


def build_items_for_tokenizer(df, tokenizer, is_test=False, max_len=512):
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    items = []
    for _, row in df.iterrows():
        ctx, bspans = build_dialog_context(row["vertical"], row["payload"])
        enc = tokenizer(ctx, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        msg_ids = [-1] * len(ids)
        for m_idx, (bs, be) in enumerate(bspans):
            for i, (os_, oe_) in enumerate(offs):
                if oe_ > os_ and os_ < be and oe_ > bs:
                    msg_ids[i] = m_idx
        limit = max_len - 2
        if len(ids) > limit:
            header_end = max(ctx.find("\n"), 0)
            header_len = 0
            for i, (os_, oe_) in enumerate(offs):
                if oe_ <= header_end:
                    header_len = i + 1
            header_len = min(header_len, 10)
            keep_tail = limit - header_len
            ids = ids[:header_len] + ids[-keep_tail:]
            offs = offs[:header_len] + offs[-keep_tail:]
            msg_ids = msg_ids[:header_len] + msg_ids[-keep_tail:]

        input_ids = [cls_id] + ids + [sep_id]
        offsets = [(0, 0)] + offs + [(0, 0)]
        token_msg_ids = [-1] + msg_ids + [-1]
        valid_mask = np.array([True] + [m != -1 for m in msg_ids] + [False], dtype=bool)

        start_pos, end_pos = -100, -100
        if not is_test:
            tgt = row["target"]
            if tgt == "NONE":
                start_pos, end_pos = 0, 0
            else:
                ts = find_target_in_buyer(ctx, bspans, tgt)
                if ts is not None:
                    idxs = [
                        k for k, (os_, oe_) in enumerate(offsets)
                        if oe_ > os_ and os_ < ts[1] and oe_ > ts[0] and token_msg_ids[k] != -1
                    ]
                    if idxs and token_msg_ids[idxs[0]] == token_msg_ids[idxs[-1]]:
                        s, e = idxs[0], idxs[-1]
                        if (e - s + 1) <= MAX_SPAN:
                            start_pos, end_pos = s, e

        items.append({
            "length": len(input_ids),
            "offsets": offsets,
            "token_msg_ids": token_msg_ids,
            "valid_mask": valid_mask,
            "context": ctx,
            "buyer_spans": bspans,
            "start_pos": start_pos,
            "end_pos": end_pos,
        })
    return items


# 3. Загрузка логитов и проверка совпадения длин
def load_pt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


tok_cache = {}
loaded = {}
for key, (path, mname) in available.items():
    data = load_pt(path)
    val_raw, test_raw = data["val_raw"], data["test_raw"]
    assert len(val_raw) == len(val), f"{key}: val_raw ({len(val_raw)}) != val ({len(val)})"
    assert len(test_raw) == len(test), f"{key}: test_raw ({len(test_raw)}) != test ({len(test)})"

    if mname not in tok_cache:
        print(f"Токенизация для {mname}...")
        tok = AutoTokenizer.from_pretrained(mname, use_fast=True)
        tok_cache[mname] = (
            build_items_for_tokenizer(val, tok, is_test=False, max_len=MAX_LEN),
            build_items_for_tokenizer(test, tok, is_test=True, max_len=MAX_LEN),
        )
    v_items, t_items = tok_cache[mname]
    v_bad = sum(len(val_raw[i][0]) != v_items[i]["length"] for i in range(len(val)))
    t_bad = sum(len(test_raw[i][0]) != t_items[i]["length"] for i in range(len(test)))
    if v_bad or t_bad:
        idx = next((i for i in range(len(val)) if len(val_raw[i][0]) != v_items[i]["length"]), 0)
        raise RuntimeError(
            f"Несовпадение длин {key} ({mname}): val={v_bad}, test={t_bad}. "
            f"Пример val[{idx}]: pt={len(val_raw[idx][0])}, tok={v_items[idx]['length']}"
        )
    loaded[key] = {"val_raw": val_raw, "test_raw": test_raw, "val_items": v_items, "test_items": t_items}
    print(f"  OK {key:6s} <- {os.path.basename(path)}")


# 4. Температурная калибровка на val.csv (NLL)
def log_softmax_masked(x, mask):
    xm = np.where(mask, x, -1e9)
    m = xm.max()
    ex = np.where(mask, np.exp(xm - m), 0.0)
    return xm - m - math.log(max(float(ex.sum()), 1e-30))


def calibrate_temp(val_raw, val_items):
    grid = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    best_t, best_nll = 1.0, 1e18
    for T in grid:
        tot, cnt = 0.0, 0
        for (sl, el), it in zip(val_raw, val_items):
            s, e = it["start_pos"], it["end_pos"]
            if s == -100 or not it["valid_mask"][s] or not it["valid_mask"][e]:
                continue
            lps = log_softmax_masked(sl.astype(np.float32) / T, it["valid_mask"])
            lpe = log_softmax_masked(el.astype(np.float32) / T, it["valid_mask"])
            tot += -0.5 * (float(lps[s]) + float(lpe[e]))
            cnt += 1
        nll = tot / max(cnt, 1)
        if nll < best_nll:
            best_nll, best_t = nll, T
    return best_t, best_nll


# Распределения по строкам-кандидатам (работает между любыми токенизаторами)
def extract_span_dists(raw_list, items, T, desc=""):
    dists = []
    for (sl, el), it in tqdm(zip(raw_list, items), total=len(items), desc=desc, leave=False):
        mask = it["valid_mask"]
        lps = log_softmax_masked(sl.astype(np.float32) / T, mask)
        lpe = log_softmax_masked(el.astype(np.float32) / T, mask)
        p_null = float(math.exp(lps[0] + lpe[0]))

        t_msg = it["token_msg_ids"]
        offs = it["offsets"]
        ctx = it["context"]
        bspans = it["buyer_spans"]
        vlen = len(lps)

        valid_s = [i for i in range(1, vlen - 1) if t_msg[i] != -1]
        if len(valid_s) > TOP_POS:
            valid_s.sort(key=lambda i: lps[i], reverse=True)
            valid_s = valid_s[:TOP_POS]

        span_p = {}
        for s in valid_s:
            m_idx = t_msg[s]
            bs, be = bspans[m_idx]
            lp_s = float(lps[s])
            for e in range(s, min(vlen - 1, s + MAX_SPAN)):
                if t_msg[e] != m_idx:
                    break
                lp = lp_s + float(lpe[e])
                if lp < -18.0:
                    continue
                cs = max(offs[s][0], bs)
                ce = min(offs[e][1], be)
                if ce <= cs:
                    continue
                txt = clean_span(ctx[cs:ce])
                if txt:
                    span_p[txt] = span_p.get(txt, 0.0) + float(math.exp(lp))

        norm = p_null + sum(span_p.values())
        if norm <= 0.0:
            dists.append((1.0, {}))
        else:
            p_null_n = p_null / norm
            if len(span_p) > 20:
                span_p = dict(sorted(span_p.items(), key=lambda kv: kv[1], reverse=True)[:20])
            dists.append((p_null_n, {k: v / norm for k, v in span_p.items()}))
    return dists


print("\nТемпературная калибровка на val.csv:")
temps, val_dists, test_dists = {}, {}, {}
for key, obj in loaded.items():
    T, nll = calibrate_temp(obj["val_raw"], obj["val_items"])
    temps[key] = T
    print(f"  {key:6s}: T={T:.2f} (val NLL={nll:.4f})")
    val_dists[key] = extract_span_dists(obj["val_raw"], obj["val_items"], T, desc=f"val {key}")
    test_dists[key] = extract_span_dists(obj["test_raw"], obj["test_items"], T, desc=f"test {key}")


# 5. Смешивание и оценка
def combine_cands(keys, weights, dist_map, mode="prob"):
    ws = np.array(weights, dtype=np.float64)
    ws = ws / ws.sum()
    n = len(dist_map[keys[0]])
    cands = []
    for i in range(n):
        all_txts = set()
        for k in keys:
            all_txts.update(dist_map[k][i][1].keys())
        if not all_txts:
            cands.append(("NONE", -1e9))
            continue

        if mode == "prob":
            p_null = sum(w * dist_map[k][i][0] for k, w in zip(keys, ws))
            log_null = math.log(max(p_null, 1e-12))
            best_txt, best_p = "NONE", -1.0
            for txt in all_txts:
                p = sum(w * dist_map[k][i][1].get(txt, 0.0) for k, w in zip(keys, ws))
                if p > best_p:
                    best_p, best_txt = p, txt
            diff = math.log(max(best_p, 1e-12)) - log_null
            cands.append((best_txt, float(max(-12.0, min(12.0, diff)))))
        elif mode == "log_odds":
            best_txt, best_lo = "NONE", -1e18
            for txt in all_txts:
                lo_sum = 0.0
                for k, w in zip(keys, ws):
                    pn, sp = dist_map[k][i]
                    pt = sp.get(txt, 0.0)
                    if pt <= 0.0:
                        lo = LOG_FLOOR
                    else:
                        lo = math.log(max(pt, 1e-12)) - math.log(max(pn, 1e-12))
                        lo = max(LOG_FLOOR, min(12.0, lo))
                    lo_sum += w * lo
                if lo_sum > best_lo:
                    best_lo, best_txt = lo_sum, txt
            cands.append((best_txt, float(best_lo)))
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return cands


def make_grid(cands):
    diffs = np.array([d for _, d in cands if d > -1e8], dtype=np.float64)
    if len(diffs) == 0:
        return np.array([0.0])
    lo = float(np.floor(np.percentile(diffs, 2)))
    hi = float(np.ceil(np.percentile(diffs, 98)))
    lo = max(min(lo, -2.0), -12.0)
    hi = min(max(hi, 4.0), 12.0)
    return np.arange(lo, hi + 0.001, 0.1)


def eval_global(df, cands):
    grid = make_grid(cands)
    best_g, best_thr, best_pv = -1.0, 0.0, {}
    for thr in grid:
        pv = {}
        for v in VERTICALS:
            mask = (df["vertical"] == v).to_numpy()
            yt = df.loc[mask, "target"].tolist()
            cv = [c for c, m in zip(cands, mask) if m]
            P = sum(d > thr for _, d in cv)
            T = sum(t != "NONE" for t in yt)
            C = sum((t != "NONE" and d > thr and s == t) for t, (s, d) in zip(yt, cv))
            pv[v] = (2 * C / (P + T)) if (P + T) > 0 else 0.0
        macro = sum(pv.values()) / 4
        if macro > best_g:
            best_g, best_thr, best_pv = macro, float(round(thr, 2)), pv
    return best_g, best_thr, best_pv


def eval_per_vert_ceiling(df, cands):
    grid = make_grid(cands)
    per_f1, per_thr = {}, {}
    for v in VERTICALS:
        mask = (df["vertical"] == v).to_numpy()
        yt = df.loc[mask, "target"].tolist()
        cv = [c for c, m in zip(cands, mask) if m]
        T = sum(t != "NONE" for t in yt)
        bf1, bthr = -1.0, 0.0
        for thr in grid:
            P = sum(d > thr for _, d in cv)
            C = sum((t != "NONE" and d > thr and s == t) for t, (s, d) in zip(yt, cv))
            f1 = (2 * C / (P + T)) if (P + T) > 0 else 0.0
            if f1 > bf1:
                bf1, bthr = f1, float(round(thr, 2))
        per_f1[v], per_thr[v] = bf1, bthr
    return sum(per_f1.values()) / 4, per_f1, per_thr


def save_sub(test_df, test_cands, thr, out_path):
    preds = [txt if (txt != "NONE" and diff > thr) else "NONE" for txt, diff in test_cands]
    sub = pd.DataFrame({"chat_id": test_df[id_col].tolist(), "target_price": preds})
    assert len(sub) == len(test_df), "Длина не совпадает с test!"
    assert (sub["chat_id"].values == test_df[id_col].values).all(), "Порядок/формат chat_id нарушен!"
    assert not sub["target_price"].isna().any(), "Есть NaN!"
    assert (sub["target_price"].str.len() > 0).all(), "Есть пустые строки!"
    assert not sub["target_price"].str.contains(r"[\r\n]", regex=True).any(), "Есть переносы строк!"
    sub.to_csv(out_path, index=False, encoding="utf-8")
    return {v: round(float((sub.loc[test_df["vertical"] == v, "target_price"] == "NONE").mean()), 3) for v in VERTICALS}


print("\nЭталонная доля NONE:")
for name, ddf in [("train", train), ("val", val)]:
    r = {v: round(float((ddf.loc[ddf["vertical"] == v, "target"] == "NONE").mean()), 3) for v in VERTICALS}
    print(f"  {name:5s}: {r}")

# 6. Сравнение одиночных моделей и ансамблей
CANDIDATE_CONFIGS = [
    ("v4_bert4",    {"base": 1, "l_ep1": 1, "l_ep2": 1, "l_ep3": 1}),
    ("rob_23",      {"r_ep2": 1, "r_ep3": 1}),
    ("rob_123",     {"r_ep1": 1, "r_ep2": 1, "r_ep3": 1}),
    ("large4_eq",   {"l_ep2": 1, "l_ep3": 1, "r_ep2": 1, "r_ep3": 1}),
    ("strong5_eq",  {"base": 1, "l_ep2": 1, "l_ep3": 1, "r_ep2": 1, "r_ep3": 1}),
    ("strong5_rob", {"base": 0.15, "l_ep2": 0.175, "l_ep3": 0.175, "r_ep2": 0.25, "r_ep3": 0.25}),
    ("all7_eq",     {"base": 1, "l_ep1": 1, "l_ep2": 1, "l_ep3": 1, "r_ep1": 1, "r_ep2": 1, "r_ep3": 1}),
    ("family_eq",   {"base": 1/3, "l_ep1": 1/9, "l_ep2": 1/9, "l_ep3": 1/9, "r_ep1": 1/9, "r_ep2": 1/9, "r_ep3": 1/9}),
    ("family_rob",  {"base": 0.20, "l_ep1": 0.10, "l_ep2": 0.125, "l_ep3": 0.125, "r_ep1": 0.05, "r_ep2": 0.20, "r_ep3": 0.20}),
]

print("\nОдиночные чекпоинты (после калибровки T, глобальный порог):")
for key in loaded:
    vc = combine_cands([key], [1.0], val_dists, mode="prob")
    g, thr, pv = eval_global(val, vc)
    pvs = " | ".join(f"{v[0]}={pv[v]:.3f}" for v in VERTICALS)
    print(f"  {key:6s} (T={temps[key]:.2f}): MACRO-F1={g:.4f} thr={thr:5.2f} | {pvs}")

print("\nСравнение ансамблей (глобальный порог на val.csv):")
results = []
for cfg_name, wdict in CANDIDATE_CONFIGS:
    if not all(k in loaded for k in wdict):
        continue
    keys = list(wdict.keys())
    ws = [wdict[k] for k in keys]
    for mode in ["prob", "log_odds"]:
        vc = combine_cands(keys, ws, val_dists, mode=mode)
        g, thr, pv = eval_global(val, vc)
        per_m, per_f1, per_thr = eval_per_vert_ceiling(val, vc)
        results.append((g, cfg_name, mode, thr, pv, per_m, per_thr, keys, ws))
        pvs = " | ".join(f"{v[0]}={pv[v]:.3f}" for v in VERTICALS)
        print(f"  {cfg_name:12s} [{mode:8s}] gF1={g:.4f} thr={thr:5.2f} ({pvs}) | perV={per_m:.4f}")

results.sort(key=lambda x: x[0], reverse=True)
print("\nТОП-5 по глобальному Macro-F1 на val.csv:")
for rank, (g, cfg_name, mode, thr, pv, per_m, per_thr, keys, ws) in enumerate(results[:5], 1):
    print(f"  #{rank} {cfg_name:12s} [{mode:8s}] gF1={g:.4f} thr={thr:5.2f} | perV={per_m:.4f} {per_thr}")

best = results[0]
best_prob = next(r for r in results if r[2] == "prob")
best_lo = next(r for r in results if r[2] == "log_odds")

print("\nСохранение сабмитов:")
for label, entry, fname in [
    ("BEST OVERALL", best,      "answer_v5_best.csv"),
    ("BEST PROB",    best_prob, "answer_v5_prob.csv"),
    ("BEST LOGODDS", best_lo,   "answer_v5_logodds.csv"),
]:
    g, cfg_name, mode, thr, pv, per_m, per_thr, keys, ws = entry
    tc = combine_cands(keys, ws, test_dists, mode=mode)
    rates = save_sub(test, tc, thr, fname)
    print(f"  {label:12s} -> {fname} ({cfg_name}/{mode}, val={g:.4f}, thr={thr:.2f}) | NONE: {rates}")
