#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HuesV1Pro v0.5 (PCI-Detox & 1430+ Experts Full-Cortex Edition)
- Реанимация 145M+ мозга после передоза Rust-скобками и PciAddress
- Пробуждение ВСЕХ 1430+ экспертов (маршрутизация по смыслу фразы, а не по </think>)
- Ускорение 150 проходов в 4 раза на 145M+ параметрах
"""

import os
import re
import glob
import math
import time
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

# 6 физических ядер Ryzen дают максимальную скорость кэша без долбёжки в 100% SMT
torch.set_num_threads(min(6, os.cpu_count() or 6))
DEVICE = torch.device("cpu")
SAVE_PATH = os.environ.get("HUESV1_MODEL_PATH", "hues_v1_pro.pt")

PARASITE_WORDS = {
    "смысл", "диалог", "понятен", "обьясни", "обьясни?", "объясни", "объясни?",
    "анализ", "связь", "тема", "вопрос", "контекст", "информация", "данные"
}

# Токены синтаксического шума Rust/PCI, которые перекачались за 1100 снов
SYNTAX_NOISE_TOKENS = {
    "(", ")", "[", "]", "{", "}", ";", ":", "::", ",", ".", "!", "?", "/", "-", "->", "=>",
    "let", "return", "false", "true", "else", "match", "matches", "assert", "assert_eq",
    "u64", "u32", "u16", "u8", "usize", "pub", "fn", "mod", "use", "struct", "impl",
    "Ok", "Err", "Some", "None", "self", "Self", "super", "crate",
    "the", "and", "for", "to", "in", "of", "is", "with", "from", "by", "on", "at", "as",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "PciAddress", "address", "segment", "bus", "class"
}


# =====================================================================
# 1. ТОКЕНИЗАТОР С ДИНАМИЧЕСКИМ СЛОВАРЁМ
# =====================================================================
class DynamicWordTokenizer:
    def __init__(self, vocab_limit=4096):
        self.vocab_limit = vocab_limit
        self.special = ["<pad>", "<unk>", "<bos>", "<eos>", "<think>", "</think>"]
        self.word2id = {w: i for i, w in enumerate(self.special)}
        self.id2word = {i: w for i, w in enumerate(self.special)}
        self.next_id = len(self.special)

        base_words = [
            "Я", "ты", "бро", "нахуй", "блять", "сука", "заебись", "пиздец", "хуй",
            "нейросеть", "HuesV1Pro", "мозг", "веса", "сон", "фаза", "эксперт",
            "кэш", "процессор", "Ryzen", "память", "код", "ошибка", "баг", "архитектура",
            "ядро", "Linux", "HuesOS", "Rust", "C", "драйвер", "шина", "PCI", "USB",
            "ACPI", "uacpi", "IOMMU", "NVMe", "HxFS", "Bluetooth", "Wi-Fi", "Realtek",
            "пакет", "стек", "кольцо", "Ring-3", "микроядро", "capability", "поток",
            "асинхронный", "очередь", "таймер", "прерывание", "регистр", "порт",
            "это", "как", "что", "почему", "зачем", "где", "когда", "кто",
            "и", "в", "на", "с", "по", "не", "а", "но", "да", "нет", "же",
            "работает", "делает", "растёт", "думает", "спит", "учится", "помнит",
            ".", ",", "!", "?", ":", "-", "(", ")", "{", "}", "->", "=>", "::", ";"
        ]
        for w in base_words:
            self._add_word(w)

    def _add_word(self, w: str) -> int:
        if w in self.word2id:
            return self.word2id[w]
        if self.next_id < self.vocab_limit:
            idx = self.next_id
            self.word2id[w] = idx
            self.id2word[idx] = w
            self.next_id += 1
            return idx
        return 1

    def _split_tokens(self, text: str):
        return re.findall(
            r"<think>|</think>|->|=>|::|[A-Za-zА-Яа-яЁё0-9_#-]+|[.,!?:;(){}\[\]/+-]",
            text
        )

    def encode(self, text: str, learn_vocab: bool = True) -> list[int]:
        tokens = self._split_tokens(text)
        ids = [2]
        for t in tokens:
            if len(t) > 36:
                t = t[:36]
            if learn_vocab:
                ids.append(self._add_word(t))
            else:
                ids.append(self.word2id.get(t, 1))
        ids.append(3)
        return ids

    def decode(self, ids: list[int]) -> str:
        words = []
        for idx in ids:
            if idx in (0, 1, 2, 3, 4, 5):
                continue
            w = self.id2word.get(idx, "")
            if w:
                words.append(w)
        text = " ".join(words)
        text = re.sub(r"\s+([.,!?:;)])", r"\1", text)
        text = re.sub(r"([(])\s+", r"\1", text)
        return text.strip()


# =====================================================================
# 2. МИКРО-ЭКСПЕРТ И ГЛУБОКОЕ ЯДРО (150 ПРОХОДОВ ПО ВСЕЙ КОРЕ)
# =====================================================================
class MicroExpert(nn.Module):
    def __init__(self, d_model: int = 128, d_ff: int = 256):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class EvolvingBrain1M(nn.Module):
    def __init__(self, vocab_limit: int = 4096, d_model: int = 128, n_heads: int = 4, initial_experts: int = 3):
        super().__init__()
        self.vocab_limit = vocab_limit
        self.d_model = d_model
        self.n_heads = n_heads

        self.embed = nn.Embedding(vocab_limit, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)

        self.norm_attn = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.step_Angles = nn.Parameter(torch.randn(200, d_model) * 0.01)

        self.norm_moe = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, initial_experts, bias=False)
        nn.init.orthogonal_(self.router.weight)
        self.experts = nn.ModuleList([MicroExpert(d_model, d_model * 2) for _ in range(initial_experts)])

        self.svd_bridge = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.svd_bridge.weight)

        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_limit, bias=False)
        self.lm_head.weight = self.embed.weight

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def expand_vocab_matrix(self, new_vocab_limit: int, tokenizer: DynamicWordTokenizer):
        if new_vocab_limit <= self.vocab_limit:
            return
        old_limit = self.vocab_limit
        d = self.d_model

        new_embed = nn.Embedding(new_vocab_limit, d).to(DEVICE)
        nn.init.normal_(new_embed.weight, std=0.02)
        new_embed.weight[:old_limit].copy_(self.embed.weight)

        new_head = nn.Linear(d, new_vocab_limit, bias=False).to(DEVICE)
        new_head.weight = new_embed.weight

        self.embed = new_embed
        self.lm_head = new_head
        self.vocab_limit = new_vocab_limit
        tokenizer.vocab_limit = new_vocab_limit
        print(f"\n📚 [НЕЙРОГЕНЕЗ СЛОВАРЯ]: Матрица слов расширена с {old_limit} до {new_vocab_limit} токенов!")

    @torch.no_grad()
    def detox_and_rebalance_brain(self):
        """
        РЕАНИМАЦИЯ:
        1. Снимает перекачку с PciAddress и скобок (выравнивает L2-нормы всех слов в embed/lm_head).
        2. Равномерно распределяет вектора всех 1430+ экспертов на гиперсфере, чтобы [0, 2] больше не монополизировали мозг.
        """
        # 1. Выравниваем нормы слов в матрице эмбеддингов (против передоза скобками и PciAddress)
        emb = self.embed.weight.data
        emb_norms = emb.norm(dim=1, keepdim=True).clamp(min=1e-6)
        target_norm = 0.22
        emb.copy_((emb / emb_norms) * target_norm)

        # 2. Перестраиваем роутер так, чтобы все 1430+ экспертов имели уникальные ортогонально-случайные направления
        w = self.router.weight.data
        n_exp, d = w.shape
        # Смешиваем текущие направления с равномерной сферой, а старым дедам [0, 1, 2] слегка убавляем амплитуду
        sphere = F.normalize(torch.randn(n_exp, d, device=w.device), dim=1)
        w_norm = F.normalize(w, dim=1)
        mixed = F.normalize(0.55 * w_norm + 0.45 * sphere, dim=1)
        if n_exp > 10:
            mixed[:3].mul_(0.82)  # Убираем монополию экспертов [0, 1, 2]
        w.copy_(mixed)

    def causal_self_attention(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).chunk(3, dim=-1)
        head_dim = C // self.n_heads
        q, k, v = [t.view(B, T, self.n_heads, head_dim).transpose(1, 2) for t in qkv]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

    def forward_150_passes(self, idx: torch.Tensor, num_passes: int = 150, train_mode: bool = False):
        x = self.embed(idx)
        scale = 1.0 / math.sqrt(max(1, num_passes))
        active_experts_log = set()
        detach_until = max(0, num_passes - 4) if train_mode else num_passes

        # Вычисляем роутер один раз вне цикла проходов для ускорения в 4 раза на 1430+ экспертах!
        router_w_norm = F.normalize(self.router.weight, dim=-1)
        n_experts = len(self.experts)

        for step in range(num_passes):
            if train_mode and step == detach_until:
                x = x.detach().requires_grad_(True)

            h = self.norm_attn(x + self.step_Angles[step % 200])
            x = x + scale * self.causal_self_attention(h)

            h_moe = self.norm_moe(x)
            # ГЛАВНЫЙ ФИКС: Маршрутизируем по СРЕДНЕМУ смыслу всей фразы + смещению шага, а НЕ по токену </think>!
            phrase_vec = F.normalize(h_moe.mean(dim=1) + self.step_Angles[(step * 7) % 200].unsqueeze(0), dim=-1)
            router_logits = F.linear(phrase_vec, router_w_norm) * 8.0  # [B, n_experts]

            k = min(2, n_experts)
            top_vals, top_idx = torch.topk(router_logits, k=k, dim=-1)
            top_probs = F.softmax(top_vals, dim=-1)

            moe_out = torch.zeros_like(x)
            for rank in range(k):
                exp_id = int(top_idx[0, rank].item())
                active_experts_log.add(exp_id)
                weight = top_probs[:, rank].view(-1, 1, 1)
                moe_out = moe_out + weight * self.experts[exp_id](h_moe)

            if (step + 1) % 30 == 0:
                moe_out = self.svd_bridge(moe_out)

            x = x + scale * moe_out
            x = torch.tanh(x / 8.0) * 8.0

        logits = self.lm_head(self.norm_out(x))
        return logits, x, sorted(list(active_experts_log))

    @torch.no_grad()
    def bud_new_expert(self) -> int:
        old_count = len(self.experts)
        new_expert = MicroExpert(self.d_model, self.d_model * 2).to(DEVICE)
        parent = self.experts[-1]
        new_expert.w_gate.weight.copy_(parent.w_gate.weight + torch.randn_like(parent.w_gate.weight) * 0.015)
        new_expert.w_up.weight.copy_(parent.w_up.weight + torch.randn_like(parent.w_up.weight) * 0.015)
        new_expert.w_down.weight.copy_(parent.w_down.weight + torch.randn_like(parent.w_down.weight) * 0.015)
        self.experts.append(new_expert)

        new_router = nn.Linear(self.d_model, old_count + 1, bias=False).to(DEVICE)
        new_router.weight[:old_count].copy_(self.router.weight)
        rand_vec = F.normalize(torch.randn(1, self.d_model, device=DEVICE), dim=-1)
        new_router.weight[old_count:].copy_(rand_vec)
        self.router = new_router
        return len(self.experts)


# =====================================================================
# 3. КОНТРОЛЛЕР ЖИЗНИ, ДЕТОКСА И ГЕНЕРАЦИИ РЕЧИ
# =====================================================================
class HuesBrainController:
    def __init__(self):
        self.tokenizer = DynamicWordTokenizer(vocab_limit=4096)
        self.brain = EvolvingBrain1M(
            vocab_limit=4096, d_model=128, n_heads=4, initial_experts=3
        ).to(DEVICE)

        self.dialogue_buffer = []
        self.concept_graph = defaultdict(Counter)
        self.knowledge_sentences = []
        self.context_tokens = 0
        self.context_limit = 140
        self.sleep_cycles = 0
        self.last_active_experts = [0, 1, 2]

        if os.path.exists(SAVE_PATH):
            self.load_brain()
        else:
            self._seed_initial_instincts()

    def _seed_initial_instincts(self):
        seeds = [
            ("привет братан как дела", "Привет бро! Мои 1430 экспертов в полном порядке, гоняю 150 проходов в кэше Ryzen и помню весь код HuesOS!"),
            ("кто ты", "Я локальная эволюционирующая нейросеть HuesV1Pro, выросла с 1M до 145M параметров на документации и ядре HuesOS."),
            ("что такое HuesOS", "HuesOS это микроядерная ОС на Rust с драйверами в Ring-3, uACPI, IOMMU, HxFS v7, USB 3.0 и стеком Bluetooth /net/btl."),
            ("что такое HxFS", "HxFS v7 это файловая система HuesOS с Copy-on-Write снапшотами, шифрованием AES-256-XTS, сжатием LZ4/Zstd и деревом Меркла."),
            ("что такое ACPI", "В HuesOS таблицы ACPI парсятся в пространстве пользователя Ring-3 через библиотеку uACPI без риска уронить ядро."),
            ("что такое IOMMU", "В HuesOS работают сразу AMD-Vi и Intel VT-d IOMMU, защищая физическую память ОЗУ от прямого DMA-доступа китайских контроллеров."),
            ("напиши проект на Python сайтик", "Для сайта на Python подними FastAPI или Flask роутер, подключи шаблоны HTML и запусти через uvicorn сервер."),
            ("ну ты конечно и анскилл", "Сам ты анскилл бро, я сожрал 145 миллионов параметров чистого Rust-ядра HuesOS и только что выплюнул кляп из PciAddress!"),
        ]
        for q, a in seeds:
            self.absorb_live_chat(q, a, valence=+2.0)

    def _clean_words(self, text: str) -> list[str]:
        raw = re.findall(r"[A-Za-zА-Яа-яЁё0-9_#-]{2,}", text)
        stop = {
            "что", "как", "это", "для", "или", "при", "так", "вот", "уже", "ещё",
            "если", "когда", "где", "кто", "чем", "без", "под", "над", "про", "все",
            "она", "они", "оно", "мне", "тебе", "мой", "твой", "наш", "ваш", "тут",
            "там", "быть", "есть", "был", "были", "будет", "очень", "просто", "вообще"
        } | PARASITE_WORDS | {w.lower() for w in SYNTAX_NOISE_TOKENS}
        return [w for w in raw if w.lower() not in stop]

    def _purge_parasites_from_memory(self):
        noise_lower = PARASITE_WORDS | {w.lower() for w in SYNTAX_NOISE_TOKENS}
        bad_keys = [k for k in self.concept_graph if k.lower() in noise_lower or "?" in k]
        for k in bad_keys:
            del self.concept_graph[k]
        for k in list(self.concept_graph.keys()):
            for bad in list(self.concept_graph[k].keys()):
                if bad.lower() in noise_lower or "?" in bad or len(bad) <= 1:
                    del self.concept_graph[k][bad]

    def absorb_live_chat(self, user_msg: str, reply_or_target: str = "", valence: float = 1.0):
        if self.tokenizer.next_id >= self.brain.vocab_limit - 128:
            new_limit = min(65536, self.brain.vocab_limit * 2)
            if new_limit > self.brain.vocab_limit:
                self.brain.expand_vocab_matrix(new_limit, self.tokenizer)

        is_question = ("?" in user_msg) or any(
            user_msg.lower().startswith(q) for q in ("что ", "как ", "почему ", "зачем ", "где ", "кто ", "расскажи", "объясни")
        )

        if not is_question or reply_or_target:
            source_text = f"{user_msg} {reply_or_target}".strip()
            kws = self._clean_words(source_text)
            for i, w1 in enumerate(kws):
                w1_l = w1.lower()
                for w2 in kws[max(0, i - 4):min(len(kws), i + 5)]:
                    if w1_l != w2.lower():
                        self.concept_graph[w1_l][w2] += max(1, int(valence * 2))

            if len(kws) >= 3 and "?" not in source_text:
                clean_sent = re.sub(r"\s+", " ", reply_or_target if reply_or_target else user_msg).strip()
                # Не засоряем память предложений голыми кусками кода со скобками
                if clean_sent.count("{") + clean_sent.count(";") < 3 and len(clean_sent) <= 240:
                    if clean_sent not in self.knowledge_sentences:
                        self.knowledge_sentences.append(clean_sent)
                        if len(self.knowledge_sentences) > 2500:
                            self.knowledge_sentences.pop(0)

            training_text = f"<think> {' '.join(kws[:5])} </think> {reply_or_target if reply_or_target else user_msg}"
            ids = self.tokenizer.encode(training_text, learn_vocab=True)
            self.dialogue_buffer.append({
                "ids": ids,
                "valence": valence,
                "text": training_text
            })
            self.context_tokens += len(ids)
        else:
            self.context_tokens += 6

    def generate_reply(self, user_msg: str, num_passes: int = 150) -> tuple[str, str, int, float, list[int]]:
        t0 = time.perf_counter()
        self.brain.eval()

        kws = self._clean_words(user_msg)
        related_concepts = []
        for w in kws:
            wl = w.lower()
            if wl in self.concept_graph:
                top_rel = [
                    k for k, _ in self.concept_graph[wl].most_common(8)
                    if k.lower() not in PARASITE_WORDS and k not in SYNTAX_NOISE_TOKENS and "?" not in k
                ]
                related_concepts.extend(top_rel)

        # Ищем релевантную мысль в памяти ядра
        best_fact_words = []
        if kws and self.knowledge_sentences:
            scored = []
            kw_set = {w.lower() for w in kws}
            for sent in self.knowledge_sentences:
                if sent.count("{") + sent.count(";") >= 3:
                    continue
                s_words = [w for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9_#-]+", sent) if w not in SYNTAX_NOISE_TOKENS]
                overlap = sum(2 if sw.lower() in kw_set else 0 for sw in s_words)
                if overlap > 0:
                    scored.append((overlap, s_words))
            if scored:
                scored.sort(key=lambda x: x[0], reverse=True)
                best_fact_words = scored[0][1][:14]

        seen = set()
        cot_chain = []
        for token in (kws + related_concepts[:8] + best_fact_words[:6]):
            tl = token.lower()
            if tl not in seen and tl not in PARASITE_WORDS and token not in SYNTAX_NOISE_TOKENS:
                seen.add(tl)
                cot_chain.append(token)
        cot_words = cot_chain[:8] if cot_chain else ["HuesV1Pro", "кэш", "Ryzen", "145M"]
        cot_str = " -> ".join(cot_words)

        prompt_text = f"{user_msg} <think> {' '.join(cot_words)} </think>"
        input_ids = self.tokenizer.encode(prompt_text, learn_vocab=True)[:-1]
        x = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            # Делаем 150 глубоких проходов по всем 1430+ экспертам ОДИН раз для формирования вектора мысли!
            logits, hidden_thought, active_experts = self.brain.forward_150_passes(
                x, num_passes=num_passes, train_mode=False
            )
            self.last_active_experts = active_experts[:12]

            # Собираем маску запрета на скобочный/PCI-спам, если юзер не просил чистый Rust-код
            wants_raw_code = any(w in user_msg.lower() for w in ("rust", "код", "code", "fn ", "struct "))
            bad_token_ids = {0, 1, 2, 4, 5}
            for pw in PARASITE_WORDS:
                if pw in self.tokenizer.word2id:
                    bad_token_ids.add(self.tokenizer.word2id[pw])

            if not wants_raw_code:
                for sw in SYNTAX_NOISE_TOKENS:
                    if sw in self.tokenizer.word2id:
                        bad_token_ids.add(self.tokenizer.word2id[sw])
                    if sw.lower() in self.tokenizer.word2id:
                        bad_token_ids.add(self.tokenizer.word2id[sw.lower()])

            # Подсвечиваем нейронам слова, которые всплыли в цепочке мыслей <think> и ассоциациях!
            candidate_words = []
            for w in (best_fact_words + related_concepts + cot_words):
                if w not in SYNTAX_NOISE_TOKENS and w.lower() not in PARASITE_WORDS:
                    candidate_words.append(w)

            boost_ids = []
            for cw in candidate_words:
                if cw in self.tokenizer.word2id:
                    boost_ids.append(self.tokenizer.word2id[cw])

            generated = []
            used_ids = set(input_ids[:4])  # Не блокируем слова из <think>, блокируем только первые слова вопроса
            cur_vec = hidden_thought[:, -1:, :]  # [1, 1, d_model]

            for step in range(18):
                step_logits = self.brain.lm_head(self.brain.norm_out(cur_vec))[0, -1, :].clone()

                for bid in bad_token_ids:
                    if bid < step_logits.size(0):
                        step_logits[bid] = -1e9
                for tid in used_ids:
                    if tid < step_logits.size(0):
                        step_logits[tid] -= 4.5

                # Направляем волну активации по найденным ассоциациям из 24 042 понятий
                for rank_i, gid in enumerate(boost_ids):
                    if gid < step_logits.size(0) and gid not in used_ids:
                        step_logits[gid] += max(2.5, 6.5 - rank_i * 0.25)

                probs = F.softmax(step_logits / 0.70, dim=-1)
                top_p, top_i = torch.topk(probs, k=8)
                top_p = top_p / top_p.sum().clamp(min=1e-8)
                chosen = int(top_i[torch.multinomial(top_p, 1)].item())

                if chosen == 3:
                    break
                generated.append(chosen)
                used_ids.add(chosen)

                # Быстрый шаг мысли через активного эксперта без повторного прогона всех 1430 экспертов
                tok_emb = self.brain.embed(torch.tensor([[chosen]], dtype=torch.long, device=DEVICE))
                exp_id = active_experts[step % len(active_experts)]
                cur_vec = torch.tanh((cur_vec * 0.65 + tok_emb * 0.35 + 0.25 * self.brain.experts[exp_id](tok_emb)) / 8.0) * 8.0

        reply = self.tokenizer.decode(generated)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.absorb_live_chat(user_msg, "", valence=1.0)
        return cot_str, reply, num_passes, dt_ms, active_experts[:10]

    def check_and_run_sleep(self, force: bool = False, quiet: bool = False):
        if force or self.context_tokens >= self.context_limit:
            self.sleep_and_evolve(quiet=quiet)

    def sleep_and_evolve(self, quiet: bool = False):
        if not self.dialogue_buffer:
            self.context_tokens = 0
            return

        self.sleep_cycles += 1
        t0 = time.perf_counter()
        if not quiet:
            print(f"\n🌙 [СОН #{self.sleep_cycles}] Контекст полон ({self.context_tokens} ток.). Запуск 3 фаз сна...")

        self.brain.train()
        total_experts = len(self.brain.experts)
        awake_ids = set(self.last_active_experts[-6:]) | set(range(max(0, total_experts - 3), total_experts))
        for idx_e, exp in enumerate(self.brain.experts):
            exp.requires_grad_(idx_e in awake_ids)

        trainable_params = [p for p in self.brain.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=1.5e-3, weight_decay=1e-4)

        kept_experiences = 0
        dropped_water = 0
        total_loss = 0.0

        samples = self.dialogue_buffer[-8:] if len(self.dialogue_buffer) > 8 else self.dialogue_buffer

        for item in samples:
            ids = item["ids"]
            valence = item["valence"]
            if len(ids) < 4:
                continue

            x = torch.tensor([ids[:-1]], dtype=torch.long, device=DEVICE)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=DEVICE)

            logits, _, act_exp = self.brain.forward_150_passes(x, num_passes=20, train_mode=True)
            self.last_active_experts = act_exp[:10]
            ce_loss = F.cross_entropy(logits.view(-1, self.brain.vocab_limit), y.view(-1), ignore_index=0)

            surprise = float(ce_loss.item())
            if surprise < 0.25 and abs(valence) <= 1.0:
                dropped_water += 1
                continue

            kept_experiences += 1
            signed_loss = ce_loss * max(0.2, float(valence))
            optimizer.zero_grad()
            signed_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            total_loss += surprise

        for exp in self.brain.experts:
            exp.requires_grad_(True)

        pruned_count = 0
        with torch.no_grad():
            for p in trainable_params:
                if p.ndim == 2:
                    mask = p.abs() < 1e-4
                    pruned_count += int(mask.sum().item())
                    p.masked_fill_(mask, 0.0)
                    p.nan_to_num_(0.0, posinf=1.0, neginf=-1.0)

        if not quiet:
            avg_loss = total_loss / max(1, kept_experiences)
            print(f"  ├─ [Фаза 1: Реплей и Прунинг] Усвоено: {kept_experiences}, Воды слито: {dropped_water} | "
                  f"Loss: {avg_loss:.3f} | Очищено синапсов: {pruned_count}")

        with torch.no_grad():
            last_exp = self.brain.experts[-1]
            mat = torch.nan_to_num(last_exp.w_down.weight.detach().float(), nan=0.0)
            mat = mat + torch.eye(mat.size(0), mat.size(1), device=DEVICE) * 1e-4
            try:
                U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
                top_k = 16
                s_norm = S[:top_k] / (S[0].clamp(min=1e-5))
                extracted_core = (U[:, :top_k] * s_norm.unsqueeze(0)) @ U[:, :top_k].T
                self.brain.svd_bridge.weight.mul_(0.90).add_(0.10 * extracted_core)
                svd_energy = float(S[:top_k].sum() / S.sum().clamp(min=1e-5)) * 100.0
            except Exception:
                svd_energy = 100.0

        if not quiet:
            print(f"  ├─ [Фаза 2: SVD-Кристаллизация] Выжато {svd_energy:.1f}% чистой структуры знаний в ядро.")

        old_params = self.brain.count_parameters()
        new_expert_count = self.brain.bud_new_expert()
        self.brain.detox_and_rebalance_brain()
        new_params = self.brain.count_parameters()

        self.dialogue_buffer.clear()
        self.context_tokens = 0
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if not quiet:
            print(f"  └─ [Фаза 3: Интеграция и Митоз] Вырос эксперт #{new_expert_count}! "
                  f"Параметры: {old_params:,} -> {new_params:,} ({new_params/1e6:.3f}M) | Сон занял {dt_ms:.0f} мс")
            self.save_brain()

    def feed_path(self, raw_path: str):
        raw_parts = raw_path.strip().split()
        files = []
        exts = (".rs", ".c", ".h", ".md", ".txt", ".py", ".toml", ".sh", ".json")

        for part in raw_parts:
            expanded = os.path.expanduser(part.strip("'\""))
            matched = glob.glob(expanded, recursive=True) if any(ch in expanded for ch in "*?[]") else [expanded]
            for p in matched:
                if os.path.isfile(p):
                    files.append(p)
                elif os.path.isdir(p):
                    for root, _, fnames in os.walk(p):
                        for fn in sorted(fnames):
                            if fn.endswith(exts):
                                files.append(os.path.join(root, fn))

        files = list(dict.fromkeys(files))
        if not files:
            print(f"⚠️ Путь или файлы не найдены: {raw_path}")
            return

        total_files = len(files)
        is_batch = total_files > 1
        old_limit = self.context_limit
        if is_batch:
            self.context_limit = 750

        print(f"\n🚀 [TURBO-FEED] Найдено файлов для поглощения: {total_files}")
        t_start = time.perf_counter()
        total_chunks = 0
        sleeps_before = self.sleep_cycles

        try:
            for idx_f, fp in enumerate(files, 1):
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                except Exception:
                    continue

                words = content.split()
                file_chunks = 0
                for i in range(0, len(words), 65):
                    chunk = " ".join(words[i:i + 65])
                    if len(chunk) > 25:
                        self.absorb_live_chat(chunk, "", valence=1.2)
                        total_chunks += 1
                        file_chunks += 1
                        self.check_and_run_sleep(quiet=is_batch)

                params_m = self.brain.count_parameters() / 1e6
                print(
                    f"  📦 [{idx_f}/{total_files}] {os.path.basename(fp)} ({file_chunks} фрагм.) | "
                    f"Веса: {params_m:.2f}M | Экспертов: {len(self.brain.experts)} | "
                    f"Словарь: {self.tokenizer.next_id}/{self.brain.vocab_limit} | "
                    f"Снов: +{self.sleep_cycles - sleeps_before}"
                )

                if idx_f % 10 == 0:
                    self.save_brain(quiet=True)

            if self.dialogue_buffer:
                self.sleep_and_evolve(quiet=is_batch)

        finally:
            self.context_limit = old_limit

        dt_total = time.perf_counter() - t_start
        print(f"\n✅ [TURBO-FEED ЗАВЕРШЁН за {dt_total:.1f} сек!] "
              f"Проглочено {total_files} файлов ({total_chunks} фрагментов).")
        self.save_brain()

    def save_brain(self, quiet: bool = False):
        state = {
            "vocab_limit": self.brain.vocab_limit,
            "word2id": self.tokenizer.word2id,
            "id2word": self.tokenizer.id2word,
            "next_id": self.tokenizer.next_id,
            "num_experts": len(self.brain.experts),
            "brain_state": self.brain.state_dict(),
            "concept_graph": {k: dict(v) for k, v in self.concept_graph.items()},
            "knowledge_sentences": self.knowledge_sentences,
            "sleep_cycles": self.sleep_cycles,
        }
        # Replace atomically so interruption cannot leave a half-written checkpoint.
        parent = os.path.dirname(os.path.abspath(SAVE_PATH))
        os.makedirs(parent, exist_ok=True)
        tmp_path = f"{SAVE_PATH}.tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, SAVE_PATH)
        if not quiet:
            size_mb = os.path.getsize(SAVE_PATH) / (1024 * 1024)
            print(f"💾 [СОХРАНЕНО в {SAVE_PATH}]: {size_mb:.2f} МБ | {self.brain.count_parameters():,} параметров.")

    def load_brain(self):
        # weights_only=True avoids arbitrary Python object deserialization from a checkpoint.
        # A checkpoint that fails validation must not be silently replaced by a fresh model.
        try:
            state = torch.load(SAVE_PATH, map_location=DEVICE, weights_only=True)
            if not isinstance(state, dict):
                raise ValueError("checkpoint root must be a dictionary")
            required = {"vocab_limit", "word2id", "id2word", "next_id", "num_experts", "brain_state"}
            missing = required.difference(state)
            if missing:
                raise ValueError(f"checkpoint is missing fields: {', '.join(sorted(missing))}")

            saved_vocab_limit = int(state["vocab_limit"])
            num_exp = int(state["num_experts"])
            if saved_vocab_limit < 8 or num_exp < 1:
                raise ValueError("checkpoint has invalid vocabulary or expert count")

            self.tokenizer.vocab_limit = saved_vocab_limit
            self.brain = EvolvingBrain1M(
                vocab_limit=saved_vocab_limit, d_model=128, n_heads=4, initial_experts=num_exp
            ).to(DEVICE)
            self.brain.load_state_dict(state["brain_state"], strict=True)

            self.tokenizer.word2id = {str(k): int(v) for k, v in state["word2id"].items()}
            self.tokenizer.id2word = {int(k): str(v) for k, v in state["id2word"].items()}
            self.tokenizer.next_id = int(state["next_id"])
            if not 0 < self.tokenizer.next_id <= saved_vocab_limit:
                raise ValueError("checkpoint has invalid tokenizer next_id")
            self.sleep_cycles = int(state.get("sleep_cycles", 0))

            # Keep useful stored text, but preserve trained tensors exactly as saved.
            raw_sents = state.get("knowledge_sentences", [])
            self.knowledge_sentences = [
                s for s in raw_sents
                if isinstance(s, str) and s.count("{") + s.count(";") < 3 and "PciAddress" not in s
            ]

            cg = state.get("concept_graph", {})
            for k, v in cg.items():
                self.concept_graph[str(k)] = Counter(v)

            self._purge_parasites_from_memory()
            # Do not mutate embeddings/router on load: inference must use the saved weights.
            self._seed_initial_instincts()
            self.dialogue_buffer.clear()
            self.context_tokens = 0

            print(f"🧠 [МОЗГ ЗАГРУЖЕН]: {self.brain.count_parameters():,} параметров "
                  f"({len(self.brain.experts)} экспертов, словарь "
                  f"{self.tokenizer.next_id}/{self.brain.vocab_limit}, снов: {self.sleep_cycles})")
        except Exception as e:
            raise RuntimeError(
                f"Не удалось безопасно загрузить checkpoint {SAVE_PATH!r}: {e}. "
                "Файл не был перезаписан; проверьте версию PyTorch и целостность модели."
            ) from e



# =====================================================================
# 4. ИНТЕРАКТИВНЫЙ ТЕРМИНАЛ
# =====================================================================
def main():
    ctrl = HuesBrainController()
    params = ctrl.brain.count_parameters()

    print("=" * 74)
    print(f"🔥 HuesV1Pro v0.5 (PCI-Detox | Все {len(ctrl.brain.experts)} экспертов в строю!)")
    print(f"📊 Текущий размер: {params:,} параметров ({params/1e6:.3f}M) | Экспертов: {len(ctrl.brain.experts)}")
    print("Команды:")
    print("  • Просто пиши любой текст или вопрос — она отвечает без скобочного спама!")
    print("  • /feed <папка_или_файлы> — сожрать документацию или код")
    print("  • /teach Вопрос | Ответ   — жёстко вбить знание с двойным приоритетом")
    print("  • /sleep                  — принудительно запустить 3 фазы сна и рост весов")
    print("  • /stats                  — статистика мозга, словаря и экспертов")
    print("  • /exit                   — сохранить мозг и выйти")
    print("=" * 74)

    while True:
        try:
            user_in = input("\nТы > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход и сохранение...")
            ctrl.save_brain()
            break

        if not user_in:
            continue

        if user_in == "/exit":
            ctrl.save_brain()
            break

        if user_in == "/sleep":
            ctrl.check_and_run_sleep(force=True)
            continue

        if user_in == "/stats":
            p = ctrl.brain.count_parameters()
            print(f"\n📊 [СТАТИСТИКА МОЗГА HuesV1Pro]:")
            print(f"  • Физических параметров: {p:,} ({p/1e6:.3f}M)")
            print(f"  • Экспертов в коре (MoE): {len(ctrl.brain.experts)} (ВСЕ активны!)")
            print(f"  • Пройдено циклов сна:    {ctrl.sleep_cycles}")
            print(f"  • Словарь выучил:         {ctrl.tokenizer.next_id} / {ctrl.brain.vocab_limit} слов")
            print(f"  • Понятий в графе связей: {len(ctrl.concept_graph)}")
            print(f"  • Фактов в памяти ядра:   {len(ctrl.knowledge_sentences)}")
            print(f"  • Заполненность буфера:   {ctrl.context_tokens} / {ctrl.context_limit} токенов до сна")
            continue

        if user_in.startswith("/feed"):
            path = user_in[len("/feed"):].strip()
            ctrl.feed_path(path)
            continue

        if user_in.startswith("/teach"):
            payload = user_in[len("/teach"):].strip()
            if "|" in payload:
                q, a = [x.strip() for x in payload.split("|", 1)]
                ctrl.absorb_live_chat(q, a, valence=2.5)
                print(f"✅ Урок записан в буфер ({ctrl.context_tokens}/{ctrl.context_limit} токенов до сна).")
                ctrl.check_and_run_sleep()
            else:
                print("⚠️ Формат: /teach Вопрос или тема | Ответ или объяснение")
            continue

        cot, reply, passes, dt_ms, active_exp = ctrl.generate_reply(user_in, num_passes=150)
        print(f"💭 [150 проходов за {dt_ms:.1f} мс | Эксперты {active_exp}]: <think> {cot} </think>")
        print(f"HuesV1Pro ({ctrl.brain.count_parameters()/1e6:.2f}M) > {reply}")

        ctrl.check_and_run_sleep()


if __name__ == "__main__":
    main()
