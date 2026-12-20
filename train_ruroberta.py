import json, math, os, random, time
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

# Проверка GPU и настройки
assert torch.cuda.is_available(), (
    "GPU не подключён! Нажми: Среда выполнения -> Сменить среду выполнения -> T4 GPU"
)

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda")
MODEL_NAME = "ai-forever/ruRoberta-large"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
VERT_WEIGHT = {"Goods": 1.0, "Transport": 1.0, "Realty": 1.2, "Services": 1.8}

MAX_LEN = 512
MAX_SPAN = 24
EPOCHS = 3
BATCH_SIZE = 8
GRAD_ACCUM = 2          # эффективный батч = 16
LR = 1.2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
USE_AMP = True

print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

# Поиск train.csv, val.csv, test.csv
def find_data_dir():
    needed = {"train.csv", "val.csv", "test.csv"}
    for cur, _, files in os.walk("."):
        if needed.issubset(set(files)):
            return cur
    raise FileNotFoundError(
        "Не найдены train.csv, val.csv и test.csv Кладем рядом со скриптом."
    )

DATA_DIR = find_data_dir()
print(f"Папка с данными: {DATA_DIR}")

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
val = pd.read_csv(os.path.join(DATA_DIR, "val.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
id_col = "chat_id" if "chat_id" in test.columns else test.columns[0]
print(f"Строк: train={len(train)}, val={len(val)}, test={len(test)} | id_col={id_col}")

# Токенизатор (ByteLevel BPE для ruRoberta-large)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
CLS_ID = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
SEP_ID = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
PAD_ID = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
print(f"Спецтокены: CLS={CLS_ID}, SEP={SEP_ID}, PAD={PAD_ID}")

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
# Собираем вход с маской: [CLS] отвечает за NONE, а спан можно искать только в репликах покупателя
# Если диалог длиннее MAX_LEN, оставляем начало (категорию) и хвост (где чаще всего финализируется торг)
def tokenize_and_align(context, buyer_spans, target=None, max_len=512):
    enc = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    msg_ids = [-1] * len(ids)
    for m_idx, (bs, be) in enumerate(buyer_spans):
        for i, (os_, oe_) in enumerate(offs):
            if oe_ > os_ and os_ < be and oe_ > bs:
                msg_ids[i] = m_idx
    limit = max_len - 2
    if len(ids) > limit:
        header_end = max(context.find("\n"), 0)
        header_len = 0
        for i, (os_, oe_) in enumerate(offs):
            if oe_ <= header_end:
                header_len = i + 1
        header_len = min(header_len, 10)
        keep_tail = limit - header_len
        ids = ids[:header_len] + ids[-keep_tail:]
        offs = offs[:header_len] + offs[-keep_tail:]
        msg_ids = msg_ids[:header_len] + msg_ids[-keep_tail:]

    input_ids = [CLS_ID] + ids + [SEP_ID]
    offsets = [(0, 0)] + offs + [(0, 0)]
    token_msg_ids = [-1] + msg_ids + [-1]
    valid_mask = [True] + [m != -1 for m in msg_ids] + [False]

    start_pos, end_pos = -100, -100
    exact_ok = False
    span_len = 0
    if target is not None:
        if target == "NONE":
            start_pos, end_pos = 0, 0
            exact_ok = True
        else:
            ts = find_target_in_buyer(context, buyer_spans, target)
            if ts is not None:
                idxs = [
                    k for k, (os_, oe_) in enumerate(offsets)
                    if oe_ > os_ and os_ < ts[1] and oe_ > ts[0] and token_msg_ids[k] != -1
                ]
                if idxs and token_msg_ids[idxs[0]] == token_msg_ids[idxs[-1]]:
                    s, e = idxs[0], idxs[-1]
                    if (e - s + 1) <= MAX_SPAN:
                        start_pos, end_pos = s, e
                        span_len = e - s + 1
                        m_idx = token_msg_ids[s]
                        bs, be = buyer_spans[m_idx]
                        cs = max(offsets[s][0], bs)
                        ce = min(offsets[e][1], be)
                        exact_ok = (clean_span(context[cs:ce]) == target)

    return {
        "input_ids": input_ids,
        "offsets": offsets,
        "token_msg_ids": token_msg_ids,
        "valid_mask": valid_mask,
        "context": context,
        "buyer_spans": buyer_spans,
        "start_pos": start_pos,
        "end_pos": end_pos,
        "exact_ok": exact_ok,
        "span_len": span_len,
    }

def prepare_items(df, is_test=False, desc="Токенизация"):
    items = []
    pos_total = pos_aligned = pos_exact = 0
    max_sl = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        ctx, bspans = build_dialog_context(row["vertical"], row["payload"])
        tgt = None if is_test else row["target"]
        it = tokenize_and_align(ctx, bspans, target=tgt, max_len=MAX_LEN)
        it["vertical"] = row["vertical"]
        it["target"] = tgt
        it["weight"] = VERT_WEIGHT[row["vertical"]]
        if not is_test and tgt != "NONE":
            pos_total += 1
            if it["start_pos"] != -100:
                pos_aligned += 1
                max_sl = max(max_sl, it["span_len"])
                if it["exact_ok"]:
                    pos_exact += 1
        items.append(it)
    if not is_test and pos_total > 0:
        print(
            f"  {desc}: позитивов={pos_total}, выровнено={pos_aligned} ({pos_aligned/pos_total*100:.1f}%), "
            f"точное совпадение={pos_exact} ({pos_exact/pos_total*100:.1f}%), max_span_len={max_sl}"
        )
    return items

train_items = prepare_items(train, is_test=False, desc="train")
val_items = prepare_items(val, is_test=False, desc="val")
test_items = prepare_items(test, is_test=True, desc="test")

train_fit = [it for it in train_items if it["start_pos"] != -100]
print(f"В обучении участвуют: {len(train_fit)} / {len(train_items)} диалогов")

class DialogSpanDataset(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        return self.items[idx]


class LengthBucketBatchSampler(Sampler):  #Группируем похожие по длине диалоги в батчи, чтобы не тратить GPU на лишний паддинг
    def __init__(self, lengths, batch_size, pool_mult=50, seed=42):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.pool_size = batch_size * pool_mult
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idxs = list(range(len(self.lengths)))
        rng.shuffle(idxs)
        batches = []
        for i in range(0, len(idxs), self.pool_size):
            pool = idxs[i:i + self.pool_size]
            pool.sort(key=lambda k: self.lengths[k], reverse=True)
            for j in range(0, len(pool), self.batch_size):
                batches.append(pool[j:j + self.batch_size])
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)

def collate_fn(batch):
    max_l = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_l), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    valid_mask = torch.zeros((bsz, max_l), dtype=torch.bool)
    start_pos = torch.full((bsz,), -100, dtype=torch.long)
    end_pos = torch.full((bsz,), -100, dtype=torch.long)
    weights = torch.ones((bsz,), dtype=torch.float32)
    lengths = []
    for i, x in enumerate(batch):
        l = len(x["input_ids"])
        lengths.append(l)
        input_ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :l] = 1
        valid_mask[i, :l] = torch.tensor(x["valid_mask"], dtype=torch.bool)
        start_pos[i] = x["start_pos"]
        end_pos[i] = x["end_pos"]
        weights[i] = x["weight"]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "valid_mask": valid_mask,
        "start_pos": start_pos,
        "end_pos": end_pos,
        "weights": weights,
        "lengths": lengths,
    }

train_lengths = [len(x["input_ids"]) for x in train_fit]
train_sampler = LengthBucketBatchSampler(train_lengths, batch_size=BATCH_SIZE, seed=SEED)
train_loader = DataLoader(DialogSpanDataset(train_fit), batch_sampler=train_sampler, collate_fn=collate_fn, num_workers=2, pin_memory=True)
val_loader = DataLoader(DialogSpanDataset(val_items), batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
test_loader = DataLoader(DialogSpanDataset(test_items), batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

# Модель 
class SpanExtractor(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        try:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            self.encoder.gradient_checkpointing_enable()
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.qa_outputs = nn.Linear(hidden, 2)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = self.dropout(out.last_hidden_state)
        logits = self.qa_outputs(h)
        return logits[:, :, 0], logits[:, :, 1]

model = SpanExtractor(MODEL_NAME).to(DEVICE)

no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
param_groups = [
    {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": WEIGHT_DECAY},
    {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
]
optimizer = torch.optim.AdamW(param_groups, lr=LR, eps=1e-6)
steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
total_steps = steps_per_epoch * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
ce_loss = nn.CrossEntropyLoss(reduction="none", ignore_index=-100)

try:
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    def amp_autocast():
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP)
except (AttributeError, TypeError):
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    def amp_autocast():
        return torch.cuda.amp.autocast(dtype=torch.float16, enabled=USE_AMP)

print(f"Оптимизатор готов: total_steps={total_steps}, warmup_steps={warmup_steps}, lr={LR}")

# Инференс, оценка и сохранение 
@torch.no_grad()
def predict_raw(loader):
    model.eval()
    raw = []
    for batch in tqdm(loader, desc="Инференс", leave=False):
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        with amp_autocast():
            sl, el = model(input_ids, attention_mask)
        sl_np = sl.float().cpu().numpy()
        el_np = el.float().cpu().numpy()
        for i, l in enumerate(batch["lengths"]):
            raw.append((sl_np[i, :l].astype(np.float16), el_np[i, :l].astype(np.float16)))
    return raw

def decode_diff(raw_list, items):
    cands = []
    for (sl, el), it in zip(raw_list, items):
        sl_f = sl.astype(np.float32)
        el_f = el.astype(np.float32)
        null_sc = float(sl_f[0] + el_f[0])
        t_msg = it["token_msg_ids"]
        offs = it["offsets"]
        ctx = it["context"]
        bspans = it["buyer_spans"]
        vlen = len(sl_f)

        best_sc = -1e18
        best_txt = "NONE"
        s_indices = [i for i in range(1, vlen - 1) if t_msg[i] != -1]
        for s in s_indices:
            m_idx = t_msg[s]
            bs, be = bspans[m_idx]
            s_val = sl_f[s]
            max_e = min(vlen - 1, s + MAX_SPAN)
            for e in range(s, max_e):
                if t_msg[e] != m_idx:
                    break
                sc = float(s_val + el_f[e])
                if sc <= best_sc:
                    continue
                cs = max(offs[s][0], bs)
                ce = min(offs[e][1], be)
                if ce <= cs:
                    continue
                txt = clean_span(ctx[cs:ce])
                if txt:
                    best_sc, best_txt = sc, txt
        cands.append((best_txt, best_sc - null_sc if best_txt != "NONE" else -1e9))
    return cands

def eval_cands(df, cands):
    diffs = np.array([d for _, d in cands if d > -1e8])
    lo = float(np.floor(np.percentile(diffs, 2))) if len(diffs) else -4.0
    hi = float(np.ceil(np.percentile(diffs, 98))) if len(diffs) else 6.0
    grid = np.arange(max(lo, -10.0), min(hi, 16.0) + 0.01, 0.2)

    best_g, best_gt = -1.0, 0.0
    for thr in grid:
        sc = []
        for v in VERTICALS:
            mask = (df["vertical"] == v).to_numpy()
            yt = df.loc[mask, "target"].tolist()
            cv = [c for c, m in zip(cands, mask) if m]
            P = sum(d > thr for _, d in cv)
            T = sum(t != "NONE" for t in yt)
            C = sum((t != "NONE" and d > thr and s == t) for t, (s, d) in zip(yt, cv))
            sc.append((2 * C / (P + T)) if (P + T) > 0 else 0.0)
        macro = sum(sc) / 4
        if macro > best_g:
            best_g, best_gt = macro, float(round(thr, 2))

    per_f1, per_thr, per_st = {}, {}, {}
    for v in VERTICALS:
        mask = (df["vertical"] == v).to_numpy()
        yt = df.loc[mask, "target"].tolist()
        cv = [c for c, m in zip(cands, mask) if m]
        T = sum(t != "NONE" for t in yt)
        bf1, bthr, bP, bC = -1.0, 0.0, 0, 0
        for thr in grid:
            P = sum(d > thr for _, d in cv)
            C = sum((t != "NONE" and d > thr and s == t) for t, (s, d) in zip(yt, cv))
            f1 = (2 * C / (P + T)) if (P + T) > 0 else 0.0
            if f1 > bf1:
                bf1, bthr, bP, bC = f1, float(round(thr, 2)), P, C
        per_f1[v], per_thr[v], per_st[v] = bf1, bthr, (bP, T, bC)
    return best_g, best_gt, sum(per_f1.values()) / 4, per_f1, per_thr, per_st

def save_sub(test_df, test_cands, thr, out_path):
    preds = [txt if (txt != "NONE" and diff > thr) else "NONE" for txt, diff in test_cands]
    sub = pd.DataFrame({"chat_id": test_df[id_col].tolist(), "target_price": preds})
    assert len(sub) == len(test_df), "Длина сабмита не совпадает с test!"
    assert not sub["target_price"].isna().any(), "Есть NaN в ответах!"
    assert not sub["target_price"].str.contains(r"[\r\n]", regex=True).any(), "Есть переносы строк!"
    sub.to_csv(out_path, index=False, encoding="utf-8")
    rates = {v: round((sub.loc[test_df["vertical"] == v, "target_price"] == "NONE").mean(), 3) for v in VERTICALS}
    print(f"  Сохранён {out_path} (глоб. порог={thr:.1f}) | доля NONE: {rates}")

# Обучение 
best_global = -1.0
best_ep = -1

for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f"ruRoberta-large Эпоха {ep}/{EPOCHS}")

    for step, batch in enumerate(pbar, 1):
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        valid_mask = batch["valid_mask"].to(DEVICE, non_blocking=True)
        start_pos = batch["start_pos"].to(DEVICE, non_blocking=True)
        end_pos = batch["end_pos"].to(DEVICE, non_blocking=True)
        weights = batch["weights"].to(DEVICE, non_blocking=True)

        with amp_autocast():
            sl, el = model(input_ids, attention_mask)
            sl_f = sl.float().masked_fill(~valid_mask, -1e9)
            el_f = el.float().masked_fill(~valid_mask, -1e9)
            l_s = ce_loss(sl_f, start_pos)
            l_e = ce_loss(el_f, end_pos)
            loss = (0.5 * (l_s + l_e) * weights).mean() / GRAD_ACCUM

        if ep == 1 and step == 1:
            assert torch.isfinite(loss), f"Неконечный loss на шаге 1: {loss.item()}"

        scaler.scale(loss).backward()
        running_loss += float(loss.item()) * GRAD_ACCUM
# FP16-обучение с накоплением градиентов: шаг оптимизатора делаем раз в GRAD_ACCUM батчей,
# а scheduler двигаем только если GradScaler не отменил шаг из-за переполнения
        if step % GRAD_ACCUM == 0 or step == len(train_loader):
            old_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() >= old_scale:
                scheduler.step()

        if step % 40 == 0 or step == len(train_loader):
            pbar.set_postfix(loss=f"{loss.item() * GRAD_ACCUM:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

    avg_loss = running_loss / len(train_loader)
    val_raw = predict_raw(val_loader)
    test_raw = predict_raw(test_loader)
    val_cands = decode_diff(val_raw, val_items)
    test_cands = decode_diff(test_raw, test_items)
    bg, bgt, bp, pf1, pthr, pst = eval_cands(val, val_cands)

    elapsed = (time.time() - t0) / 60
    print(f"\n--- ruRoberta-large Итоги эпохи {ep} ({elapsed:.1f} мин) | loss={avg_loss:.4f} ---")
    print(f"  Глобальный порог={bgt:.1f} -> MACRO-F1={bg:.4f}")
    for v in VERTICALS:
        P, T, C = pst[v]
        print(f"    {v:10s}: thr={pthr[v]:5.1f} | F1={pf1[v]:.4f} (P={P}, T={T}, C={C})")
    print(f"  Пороги по вертикалям -> MACRO-F1={bp:.4f}")

    logits_path = f"ruroberta_large_ep{ep}_logits.pt"
    torch.save({"val_raw": val_raw, "test_raw": test_raw}, logits_path)
    print(f"  СОХРАНЕНЫ ЛОГИТЫ: {logits_path} ({os.path.getsize(logits_path)/1024/1024:.1f} MB) ")
    save_sub(test, test_cands, bgt, f"answer_ruroberta_ep{ep}.csv")

    if bg > best_global:
        best_global = bg
        best_ep = ep
        save_sub(test, test_cands, bgt, "answer_ruroberta_best.csv")
        print(f"  НОВЫЙ ЛУЧШИЙ: эпоха {ep} (global MACRO-F1={bg:.4f})")

print(f"\n Лучшая эпоха: {best_ep} (global MACRO-F1={best_global:.4f})")
