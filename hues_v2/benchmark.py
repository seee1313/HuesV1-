"""Two evaluation benchmarks for HuesV2 vs BaselineGPT:
1) Russian Language & Literacy (RU_GRAMMAR)
2) Rust Coding & Idioms (RUST_CODING)
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

from .tokenizer import ByteBPETokenizer


# ---------------------------------------------------------------------------
# Benchmark 1: Russian Language & Literacy (held-out texts + minimal pairs + prompts)
# Strictly disjoint from datasets.py training samples.
# ---------------------------------------------------------------------------

RU_HELDOUT_TEXTS: tuple[str, ...] = (
    "Ранним осенним утром туман медленно поднимался над холодной рекой, открывая дальний сосновый бор и узкую тропинку вдоль берега.",
    "Чтобы программа работала стабильно под высокой нагрузкой, инженер должен заранее продумать обработку ошибок и освобождение ресурсов.",
    "Солнечный свет пробивался сквозь плотную листву дубов, рисуя на влажной земле причудливые узоры из теней и золотых бликов.",
    "Математическое доказательство отличается от догадки тем, что опирается на строгие определения и последовательные логические шаги.",
    "В небольшой мастерской на краю города старый часовщик аккуратно собирал латунный механизм карманных часов, проверяя каждую шестерёнку.",
    "<user> Объясни простыми словами, зачем операционной системе нужна виртуальная память. <assistant> Виртуальная память даёт каждому процессу изолированное адресное пространство и не позволяет одной программе случайно испортить данные другой.",
    "<user> В чём разница между стеком и кучей? <assistant> Стек работает очень быстро и автоматически освобождает локальные переменные при выходе из функции, а куча подходит для данных с произвольным временем жизни.",
    "<user> Почему важно проверять гипотезы на независимой тестовой выборке? <assistant> Модель может просто запомнить тренировочные примеры. Независимый тест показывает, научилась ли она обобщать правила на новые задачи.",
    "Хороший технический текст всегда пишется ясно и без лишней воды: читатель должен сразу улавливать главную мысль каждого абзаца.",
    "Когда поезд выехал из тоннеля, за окном неожиданно открылась широкая горная долина с чистым озером и далёкими снежными вершинами.",
    "Для надёжного резервного копирования недостаточно скопировать файлы один раз — необходимо регулярно проверять, что архив действительно открывается без сбоев.",
    "Настоящее мастерство приходит не от заучивания готовых рецептов, а от глубокого понимания причин, по которым система ведёт себя так или иначе.",
)

# Format: (category, grammatically_correct_sentence, incorrect_sentence)
RU_GRAMMAR_PAIRS: tuple[tuple[str, str, str], ...] = (
    # -тся / -ться
    ("verb_tsya", "Ученику нужно внимательно готовиться к сложному экзамену.", "Ученику нужно внимательно готовится к сложному экзамену."),
    ("verb_tsya", "Солнце скоро начнёт прятаться за тёмными облаками.", "Солнце скоро начнёт прятатся за тёмными облаками."),
    ("verb_tsya", "Эта задача решается гораздо проще, чем кажется.", "Эта задача решаеться гораздо проще, чем кажется."),
    ("verb_tsya", "Хороший специалист не боится признавать свои ошибки.", "Хороший специалист не боиться признавать свои ошибки."),
    ("verb_tsya", "Мы планируем встретиться у входа в библиотеку.", "Мы планируем встретится у входа в библиотеку."),
    ("verb_tsya", "Холодный ветер усиливается ближе к полуночи.", "Холодный ветер усиливаеться ближе к полуночи."),
    ("verb_tsya", "Не стоит торопиться с выводами до конца проверки.", "Не стоит торопится с выводами до конца проверки."),
    ("verb_tsya", "Новые данные автоматически сохраняются на диске.", "Новые данные автоматически сохраняються на диске."),
    # Н / НН и правописание корней/суффиксов
    ("spelling_nn", "В центре комнаты стоял массивный деревянный стол.", "В центре комнаты стоял массивный деревяный стол."),
    ("spelling_nn", "Архитектор спроектировал светлый стеклянный купол.", "Архитектор спроектировал светлый стекляный купол."),
    ("spelling_nn", "Старинный оловянный солдатик лежал на верхней полке.", "Старинный оловяный солдатик лежал на верхней полке."),
    ("spelling_nn", "Прохладный ветреный день постепенно перешёл в тихий вечер.", "Прохладный ветренный день постепенно перешёл в тихий вечер."),
    ("spelling_nn", "Посреди двора стоял высокий каменный колодец.", "Посреди двора стоял высокий каменый колодец."),
    ("spelling_nn", "Студент аккуратно заполнил утренний отчёт о практике.", "Студент аккуратно заполнил утрений отчёт о практике."),
    ("spelling_nn", "Он представил подробный письменный план работы.", "Он представил подробный писменный план работы."),
    ("spelling_nn", "Туристы вышли на безветренную лесную поляну.", "Туристы вышли на безветреную лесную поляну."),
    # Падежное управление и предлоги
    ("cases_prep", "Отдел действовал строго согласно приказу руководителя.", "Отдел действовал строго согласно приказа руководителя."),
    ("cases_prep", "Проект запустили вовремя благодаря поддержке опытных коллег.", "Проект запустили вовремя благодаря поддержки опытных коллег."),
    ("cases_prep", "Путешественники добрались до перевала вопреки мрачным прогнозам.", "Путешественники добрались до перевала вопреки мрачных прогнозов."),
    ("cases_prep", "В течение всей недели шли проливные осенние дожди.", "В течении всей недели шли проливные осенние дожди."),
    ("cases_prep", "По приезде в столицу гости сразу направились в музей.", "По приезду в столицу гости сразу направились в музей."),
    ("cases_prep", "Работа была завершена впоследствии без единого сбоя.", "Работа была завершена в последствии без единого сбоя."),
    ("cases_prep", "Вследствие сильного снегопада движение по трассе замедлилось.", "В следствие сильного снегопада движение по трассе замедлилось."),
    ("cases_prep", "По окончании конференции участники обменялись контактами.", "По окончанию конференции участники обменялись контактами."),
    # НЕ слитно/раздельно и союзы
    ("particles", "К сожалению, прибор не был готов к повторному испытанию.", "К сожалению, прибор небыл готов к повторному испытанию."),
    ("particles", "Чтобы найти утечку памяти, проверь жизненный цикл буфера.", "Что бы найти утечку памяти, проверь жизненный цикл буфера."),
    ("particles", "Несмотря на сильный мороз, экспедиция продолжила путь.", "Не смотря на сильный мороз, экспедиция продолжила путь."),
    ("particles", "Напарник тоже заметил странное отклонение в показаниях датчика.", "Напарник то же заметил странное отклонение в показаниях датчика."),
    ("particles", "Этот вариант ничуть не хуже предыдущего решения.", "Этот вариант нечуть не хуже предыдущего решения."),
    ("particles", "Мастер не смог сразу определить причину поломки.", "Мастер несмог сразу определить причину поломки."),
    ("particles", "Он не знал, куда положили запасной ключ от лаборатории.", "Он незнал, куда положили запасной ключ от лаборатории."),
    ("particles", "Затем мы также проверили журнал системных событий.", "Затем мы так же проверили журнал системных событий."),
    # Речевая норма и согласование
    ("usage_norm", "Перед выходом на улицу нужно надеть тёплую куртку.", "Перед выходом на улицу нужно одеть тёплую куртку."),
    ("usage_norm", "Пожалуйста, не клади тяжёлые предметы на стеклянную крышку.", "Пожалуйста, не ложи тяжёлые предметы на стеклянную крышку."),
    ("usage_norm", "Их новый дом стоит на тихом холме возле соснового леса.", "Ихний новый дом стоит на тихом холме возле соснового леса."),
    ("usage_norm", "Книга, которую я вчера взял у друга, оказалась очень полезной.", "Книга, которой я вчера взял у друга, оказалась очень полезной."),
    ("usage_norm", "У нас осталось меньше половины запаса пресной воды.", "У нас осталось менее половины запасав пресной воды."),
    ("usage_norm", "Оба молодых исследователя получили заслуженную награду.", "Обои молодых исследователя получили заслуженную награду."),
    ("usage_norm", "Поезжай прямо по главной дороге до старого моста.", "Ехай прямо по главной дороге до старого моста."),
    ("usage_norm", "В корзине лежало около пяти килограммов спелых яблок.", "В корзине лежало около пяти килограмм спелых яблок."),
)

RU_GENERATION_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "prompt": "<user> Привет! Как дела и чем ты занимаешься? <assistant>",
        "keywords": ("привет", "помо", "работ", "готов", "модель", "дела"),
    },
    {
        "prompt": "<user> Объясни кратко, почему вода замерзает при нуле градусов. <assistant>",
        "keywords": ("вод", "лёд", "лед", "температур", "молекул", "холод"),
    },
    {
        "prompt": "<user> Зачем программисту писать автоматические тесты? <assistant>",
        "keywords": ("тест", "ошиб", "код", "провер", "надеж", "надёж"),
    },
    {
        "prompt": "<user> В чём разница между оперативной памятью и жёстким диском? <assistant>",
        "keywords": ("памят", "диск", "быстр", "данн", "хранен"),
    },
    {
        "prompt": "<user> Напиши одно грамотное предложение о пользе чтения книг. <assistant>",
        "keywords": ("книг", "чтен", "знан", "словар", "мышл", "развив"),
    },
    {
        "prompt": "<user> Почему важно делать резервные копии важных документов? <assistant>",
        "keywords": ("копи", "данн", "потер", "сохран", "файл", "диск"),
    },
)


# ---------------------------------------------------------------------------
# Benchmark 2: Rust Coding & Idioms (held-out code + syntax pairs + completions)
# ---------------------------------------------------------------------------

RUST_HELDOUT_SNIPPETS: tuple[str, ...] = (
    """pub struct RingCounter {
    value: u32,
    limit: u32,
}

impl RingCounter {
    pub const fn new(limit: u32) -> Self {
        Self { value: 0, limit }
    }

    pub fn next(&mut self) -> u32 {
        let cur = self.value;
        if self.limit > 0 {
            self.value = (self.value + 1) % self.limit;
        }
        cur
    }
}""",
    """pub fn binary_search_u64(slice: &[u64], target: u64) -> Option<usize> {
    let mut lo = 0usize;
    let mut hi = slice.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if slice[mid] == target {
            return Some(mid);
        } else if slice[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}""",
    """#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseErr {
    EmptyInput,
    InvalidDigit,
    Overflow,
}

pub fn parse_hex_u32(src: &str) -> Result<u32, ParseErr> {
    if src.is_empty() {
        return Err(ParseErr::EmptyInput);
    }
    let mut acc: u32 = 0;
    for b in src.bytes() {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return Err(ParseErr::InvalidDigit),
        };
        acc = acc.checked_mul(16).ok_or(ParseErr::Overflow)?;
        acc = acc.checked_add(digit).ok_or(ParseErr::Overflow)?;
    }
    Ok(acc)
}""",
    """pub trait ByteSink {
    fn write_byte(&mut self, byte: u8) -> Result<(), ()>;

    fn write_all_bytes(&mut self, data: &[u8]) -> Result<(), ()> {
        for &b in data {
            self.write_byte(b)?;
        }
        Ok(())
    }
}""",
    """pub fn checksum_xor(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |acc, &b| acc ^ b)
}

pub fn count_prefix_zeros(data: &[u8]) -> usize {
    data.iter().take_while(|&&b| b == 0).count()
}""",
    """pub struct FixedStack<const N: usize> {
    buf: [u64; N],
    len: usize,
}

impl<const N: usize> FixedStack<N> {
    pub const fn new() -> Self {
        Self { buf: [0; N], len: 0 }
    }

    pub fn push(&mut self, item: u64) -> bool {
        if self.len >= N {
            return false;
        }
        self.buf[self.len] = item;
        self.len += 1;
        true
    }

    pub fn pop(&mut self) -> Option<u64> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.buf[self.len])
    }
}""",
    """pub fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let idx = line.find('=')?;
    let (left, right) = line.split_at(idx);
    Some((left.trim(), right[1..].trim()))
}""",
    """#[derive(Clone, Copy)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
}""",
)

# Format: (category, valid_rust_code, invalid_rust_code)
RUST_SYNTAX_PAIRS: tuple[tuple[str, str, str], ...] = (
    # Function return expressions & semicolon errors
    ("fn_return", "pub fn square(x: i32) -> i32 {\n    x * x\n}", "pub fn square(x: i32) -> i32 {\n    x * x;\n}"),
    ("fn_return", "pub fn identity(v: usize) -> usize {\n    v\n}", "pub fn identity(v: usize) => usize {\n    v\n}"),
    ("fn_return", "pub fn is_even(n: u64) -> bool {\n    n % 2 == 0\n}", "pub fn is_even(n: u64) -> bool {\n    return n % 2 == 0\n};"),
    ("fn_return", "pub fn zero_pair() -> (u8, u8) {\n    (0, 0)\n}", "pub fn zero_pair() -> [u8, u8] {\n    (0, 0)\n}"),
    ("fn_return", "pub fn wrap_ok(val: i32) -> Result<i32, ()> {\n    Ok(val)\n}", "pub fn wrap_ok(val: i32) -> Result<i32, ()> {\n    Some(val)\n}"),
    ("fn_return", "pub fn unwrap_or_zero(opt: Option<u32>) -> u32 {\n    opt.unwrap_or(0)\n}", "pub fn unwrap_or_zero(opt: Option<u32>) -> u32 {\n    opt.unwrap_else(0)\n}"),
    ("fn_return", "pub fn double_slice(nums: &[i32]) -> i32 {\n    nums.iter().map(|x| x * 2).sum()\n}", "pub fn double_slice(nums: &[i32]) -> i32 {\n    nums.iter().map((x) => x * 2).sum()\n}"),
    ("fn_return", "pub fn get_first(xs: &[u8]) -> Option<&u8> {\n    xs.first()\n}", "pub fn get_first(xs: &[u8]) -> Option<&u8> {\n    xs.first();\n}"),
    # Mutability & borrowing
    ("mut_borrow", "pub fn inc_all(xs: &mut [u32]) {\n    for x in xs.iter_mut() {\n        *x += 1;\n    }\n}", "pub fn inc_all(xs: &[u32]) {\n    for x in xs.iter_mut() {\n        *x += 1;\n    }\n}"),
    ("mut_borrow", "pub fn acc_sum(n: u32) -> u32 {\n    let mut total = 0;\n    for i in 0..n {\n        total += i;\n    }\n    total\n}", "pub fn acc_sum(n: u32) -> u32 {\n    let total = 0;\n    for i in 0..n {\n        total += i;\n    }\n    total\n}"),
    ("mut_borrow", "pub fn set_first(buf: &mut [u8], v: u8) {\n    if !buf.is_empty() {\n        buf[0] = v;\n    }\n}", "pub fn set_first(buf: &[u8], v: u8) {\n    if !buf.is_empty() {\n        buf[0] = v;\n    }\n}"),
    ("mut_borrow", "pub fn swap_pair(a: &mut u64, b: &mut u64) {\n    core::mem::swap(a, b);\n}", "pub fn swap_pair(a: &u64, b: &u64) {\n    core::mem::swap(a, b);\n}"),
    ("mut_borrow", "pub fn take_len(s: &str) -> usize {\n    s.len()\n}", "pub fn take_len(s: str) -> usize {\n    s.len()\n}"),
    ("mut_borrow", "pub fn clear_flag(flag: &mut bool) {\n    *flag = false;\n}", "pub fn clear_flag(flag: &mut bool) {\n    flag = false;\n}"),
    ("mut_borrow", "pub fn read_byte(arr: &[u8; 4], idx: usize) -> Option<u8> {\n    arr.get(idx).copied()\n}", "pub fn read_byte(arr: &[u8; 4], idx: usize) -> Option<u8> {\n    arr[idx]\n}"),
    ("mut_borrow", "pub fn clone_vec(src: &[u8]) -> Vec<u8> {\n    src.to_vec()\n}", "pub fn clone_vec(src: &[u8]) -> Vec<u8> {\n    src.to_vec();\n}"),
    # Pattern matching & control flow
    ("match_ctrl", "pub fn code_to_str(code: u8) -> &'static str {\n    match code {\n        0 => \"ok\",\n        1 => \"busy\",\n        _ => \"err\",\n    }\n}", "pub fn code_to_str(code: u8) -> &'static str {\n    match code {\n        0 -> \"ok\",\n        1 -> \"busy\",\n        _ -> \"err\",\n    }\n}"),
    ("match_ctrl", "pub fn opt_add_one(x: Option<i32>) -> Option<i32> {\n    let v = x?;\n    Some(v + 1)\n}", "pub fn opt_add_one(x: Option<i32>) -> Option<i32> {\n    let v = x!;\n    Some(v + 1)\n}"),
    ("match_ctrl", "pub fn check_pos(x: i32) -> bool {\n    if x > 0 { true } else { false }\n}", "pub fn check_pos(x: i32) -> bool {\n    if (x > 0) then { true } else { false }\n}"),
    ("match_ctrl", "pub fn map_or_default(x: Option<u16>) -> u16 {\n    if let Some(v) = x { v } else { 0 }\n}", "pub fn map_or_default(x: Option<u16>) -> u16 {\n    if let Some(v) == x { v } else { 0 }\n}"),
    ("match_ctrl", "pub fn count_true(flags: &[bool]) -> usize {\n    flags.iter().filter(|&&f| f).count()\n}", "pub fn count_true(flags: &[bool]) -> usize {\n    flags.iter().filter(|&&f| f == 1).count()\n}"),
    ("match_ctrl", "pub fn safe_div(a: i64, b: i64) -> Option<i64> {\n    if b == 0 { None } else { Some(a / b) }\n}", "pub fn safe_div(a: i64, b: i64) -> Option<i64> {\n    if b = 0 { None } else { Some(a / b) }\n}"),
    ("match_ctrl", "pub fn classify(n: i32) -> i32 {\n    match n {\n        x if x < 0 => -1,\n        0 => 0,\n        _ => 1,\n    }\n}", "pub fn classify(n: i32) -> i32 {\n    switch n {\n        case 0: 0,\n        default: 1,\n    }\n}"),
    ("match_ctrl", "pub fn loop_until(mut n: u32) -> u32 {\n    loop {\n        if n >= 10 { break n; }\n        n += 1;\n    }\n}", "pub fn loop_until(mut n: u32) -> u32 {\n    loop {\n        if n >= 10 { break n; };\n        n++;\n    }\n}"),
    # Structs, traits & visibility
    ("types_traits", "pub struct Header {\n    pub magic: u32,\n    pub version: u16,\n}", "struct pub Header {\n    pub magic: u32,\n    pub version: u16,\n}"),
    ("types_traits", "impl Default for Header {\n    fn default() -> Self {\n        Self { magic: 0, version: 1 }\n    }\n}", "impl Header for Default {\n    fn default() -> Self {\n        Self { magic: 0, version: 1 }\n    }\n}"),
    ("types_traits", "pub enum State {\n    Idle,\n    Running(u32),\n}", "pub enum State {\n    Idle;\n    Running(u32);\n}"),
    ("types_traits", "#[derive(Debug, Clone, Copy)]\npub struct Point {\n    pub x: i32,\n    pub y: i32,\n}", "@derive(Debug, Clone, Copy)\npub struct Point {\n    pub x: i32,\n    pub y: i32,\n}"),
    ("types_traits", "pub trait Reset {\n    fn reset(&mut self);\n}", "pub interface Reset {\n    fn reset(&mut self);\n}"),
    ("types_traits", "pub const PAGE_SIZE: usize = 4096;", "pub const PAGE_SIZE = 4096;"),
    ("types_traits", "pub fn make_slice<'a>(buf: &'a [u8]) -> &'a [u8] {\n    buf\n}", "pub fn make_slice<a'>(buf: &a' [u8]) -> &a' [u8] {\n    buf\n}"),
    ("types_traits", "pub unsafe fn read_volatile_u32(ptr: *const u32) -> u32 {\n    core::ptr::read_volatile(ptr)\n}", "pub unsafe fn read_volatile_u32(ptr: *const u32) -> u32 {\n    unsafe -> core::ptr::read_volatile(ptr)\n}"),
)

RUST_COMPLETION_TASKS: tuple[dict[str, Any], ...] = (
    {
        "name": "clamp_u32",
        "prefix": "/// Clamp value into [lo, hi].\npub fn clamp_u32(x: u32, lo: u32, hi: u32) -> u32 {\n",
        "expected_tokens": ("if", "lo", "hi", "return", "clamp", "else", "<", ">"),
    },
    {
        "name": "sum_even",
        "prefix": "/// Sum all even integers in slice.\npub fn sum_even(nums: &[i32]) -> i32 {\n",
        "expected_tokens": ("iter", "for", "sum", "filter", "%", "2", "mut"),
    },
    {
        "name": "safe_div",
        "prefix": "/// Divide a by b, returning None on division by zero.\npub fn safe_div(a: i64, b: i64) -> Option<i64> {\n",
        "expected_tokens": ("None", "Some", "if", "0", "match", "/"),
    },
    {
        "name": "contains_byte",
        "prefix": "/// Return true if needle exists in haystack.\npub fn contains_byte(haystack: &[u8], needle: u8) -> bool {\n",
        "expected_tokens": ("iter", "any", "for", "contains", "true", "false", "=="),
    },
    {
        "name": "parse_on_off",
        "prefix": "/// Parse \"on\" -> Ok(true), \"off\" -> Ok(false), else Err(()).\npub fn parse_on_off(s: &str) -> Result<bool, ()> {\n",
        "expected_tokens": ("match", "Ok", "Err", "true", "false", "if"),
    },
    {
        "name": "struct_counter",
        "prefix": "pub struct Counter { pub n: u32 }\nimpl Counter {\n    pub fn inc(&mut self) -> u32 {\n",
        "expected_tokens": ("self", "n", "+=", "1", "return"),
    },
    {
        "name": "min_slice",
        "prefix": "/// Return minimum element or None if empty.\npub fn min_slice(xs: &[u32]) -> Option<u32> {\n",
        "expected_tokens": ("iter", "min", "copied", "None", "Some", "for", "if"),
    },
    {
        "name": "align_up",
        "prefix": "/// Align address up to power-of-two align.\npub const fn align_up(addr: usize, align: usize) -> usize {\n",
        "expected_tokens": ("align", "addr", "1", "&", "!", "+", "-"),
    },
)


def get_benchmark_forbidden_texts() -> set[str]:
    """Return normalized benchmark strings so dataset builders can strictly prevent leakage."""
    items: list[str] = list(RU_HELDOUT_TEXTS) + list(RUST_HELDOUT_SNIPPETS)
    for _, good, bad in RU_GRAMMAR_PAIRS:
        items.extend((good, bad))
    for _, good, bad in RUST_SYNTAX_PAIRS:
        items.extend((good, bad))
    return {" ".join(x.split()).lower() for x in items}


@torch.no_grad()
def _score_sequences_nll(
    model,
    tokenizer: ByteBPETokenizer,
    texts: list[str],
    device: torch.device,
) -> list[tuple[float, int, int]]:
    """
    Compute exact per-text (sum_nll_nats, token_count, utf8_byte_count) under model.
    Uses total sequence negative log-likelihood so BPE segmentation never biases pair scoring.
    """
    was_training = model.training
    model.eval()
    max_seq = int(getattr(model.cfg, "max_seq_len", 512))
    out_scores: list[tuple[float, int, int]] = []
    try:
        for txt in texts:
            ids = tokenizer.encode(txt, add_bos=True, add_eos=False)
            if len(ids) < 2:
                out_scores.append((0.0, 0, max(1, len(txt.encode("utf-8")))))
                continue
            if len(ids) > max_seq:
                ids = ids[:max_seq]
            seq = torch.tensor([ids], dtype=torch.long, device=device)
            res = model(seq[:, :-1])
            logits = res["logits"].float()
            targets = seq[:, 1:]
            nll = float(
                F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    reduction="sum",
                ).item()
            )
            n_tok = int(targets.numel())
            n_bytes = max(1, len(txt.encode("utf-8")))
            out_scores.append((nll, n_tok, n_bytes))
    finally:
        if was_training:
            model.train()
    return out_scores


def _eval_heldout(
    model,
    tokenizer: ByteBPETokenizer,
    texts: list[str],
    device: torch.device,
) -> dict[str, float]:
    scores = _score_sequences_nll(model, tokenizer, texts, device)
    tot_nll = sum(s[0] for s in scores)
    tot_tok = max(1, sum(s[1] for s in scores))
    tot_bytes = max(1, sum(s[2] for s in scores))
    avg_loss = tot_nll / tot_tok
    ppl = math.exp(min(20.0, avg_loss))
    bpb = tot_nll / (tot_bytes * math.log(2.0))
    return {"loss": avg_loss, "ppl": ppl, "bpb": bpb}


def _eval_minimal_pairs(
    model,
    tokenizer: ByteBPETokenizer,
    pairs: tuple[tuple[str, str, str], ...],
    device: torch.device,
) -> dict[str, Any]:
    goods = [g for _, g, _ in pairs]
    bads = [b for _, _, b in pairs]
    g_scores = _score_sequences_nll(model, tokenizer, goods, device)
    b_scores = _score_sequences_nll(model, tokenizer, bads, device)

    correct = 0
    by_cat: dict[str, list[int]] = {}
    for (cat, _, _), (g_nll, _, _), (b_nll, _, _) in zip(pairs, g_scores, b_scores):
        win = 1 if g_nll < b_nll else 0
        correct += win
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][0] += win
        by_cat[cat][1] += 1

    cat_acc = {k: v[0] / max(1, v[1]) for k, v in by_cat.items()}
    return {
        "accuracy": correct / max(1, len(pairs)),
        "correct": correct,
        "total": len(pairs),
        "by_category": cat_acc,
    }


def _cyrillic_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for ch in letters if ("а" <= ch.lower() <= "я") or ch.lower() == "ё")
    return cyr / len(letters)


def _distinct_2(text: str) -> float:
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", text.lower())
    if len(words) < 2:
        return 1.0 if words else 0.0
    bigrams = list(zip(words[:-1], words[1:]))
    return len(set(bigrams)) / max(1, len(bigrams))


@torch.no_grad()
def _eval_ru_generation(
    model,
    tokenizer: ByteBPETokenizer,
    device: torch.device,
    max_new_tokens: int = 36,
) -> dict[str, Any]:
    cyr_scores: list[float] = []
    dist_scores: list[float] = []
    kw_hits = 0
    non_empty = 0
    samples: list[dict[str, str]] = []

    for item in RU_GENERATION_PROMPTS:
        prompt = item["prompt"]
        ids = tokenizer.encode(prompt, add_bos=True)
        pt = torch.tensor([ids], dtype=torch.long, device=device)
        out_ids, _ = model.generate(
            pt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            repetition_penalty=1.08,
            no_repeat_ngram_size=3,
            eos_id=tokenizer.eos_id,
        )
        reply = tokenizer.decode(out_ids[0, len(ids) :].tolist(), skip_special=True).strip()
        if reply:
            non_empty += 1
        cyr_scores.append(_cyrillic_ratio(reply))
        dist_scores.append(_distinct_2(reply))
        low = reply.lower()
        if any(kw in low for kw in item["keywords"]):
            kw_hits += 1
        samples.append({"prompt": prompt, "reply": reply})

    n = max(1, len(RU_GENERATION_PROMPTS))
    return {
        "cyrillic_ratio": sum(cyr_scores) / n,
        "distinct_2": sum(dist_scores) / n,
        "keyword_rate": kw_hits / n,
        "non_empty_rate": non_empty / n,
        "samples": samples,
    }


def _extract_balanced_rust_fn(prefix: str, completion: str) -> str:
    """Trim generated completion right when the function's opening brace closes."""
    full = prefix + completion
    depth = 0
    started = False
    end_idx = len(full)
    in_str = False
    escape = False
    for idx, ch in enumerate(full):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
            started = True
        elif ch == "}" and started:
            depth -= 1
            if depth == 0:
                end_idx = idx + 1
                break
    return full[:end_idx]


def _rust_structural_ok(code: str, prefix: str) -> bool:
    body = code[len(prefix) :].strip()
    if len(body) < 2:
        return False
    # Balance {}, (), [] ignoring string literals
    stack: list[str] = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    in_str = False
    escape = False
    for ch in code:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                return False
            stack.pop()
    if stack:
        return False
    # Reject accidental Cyrillic leakage inside Rust code bodies
    if any(("а" <= c.lower() <= "я") or c.lower() == "ё" for c in body):
        return False
    return True


@torch.no_grad()
def _eval_rust_completions(
    model,
    tokenizer: ByteBPETokenizer,
    device: torch.device,
    max_new_tokens: int = 44,
) -> dict[str, Any]:
    rustc_bin = shutil.which("rustc")
    syntax_ok = 0
    pattern_ok = 0
    compile_ok = 0
    samples: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for task in RUST_COMPLETION_TASKS:
            prefix = task["prefix"]
            ids = tokenizer.encode(prefix, add_bos=True)
            pt = torch.tensor([ids], dtype=torch.long, device=device)
            out_ids, _ = model.generate(
                pt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                repetition_penalty=1.08,
                no_repeat_ngram_size=3,
                eos_id=tokenizer.eos_id,
            )
            gen_txt = tokenizer.decode(out_ids[0, len(ids) :].tolist(), skip_special=True)
            fn_code = _extract_balanced_rust_fn(prefix, gen_txt)
            body = fn_code[len(prefix) :]
            st_ok = _rust_structural_ok(fn_code, prefix)
            pat_ok = any(tok in body for tok in task["expected_tokens"])
            if st_ok:
                syntax_ok += 1
            if pat_ok:
                pattern_ok += 1

            compiled: bool | None = None
            if rustc_bin is not None:
                rs_file = tmp_path / f"{task['name']}.rs"
                rmeta_file = tmp_path / f"lib{task['name']}.rmeta"
                rs_file.write_text("#![allow(dead_code, unused_variables)]\n" + fn_code, encoding="utf-8")
                proc = subprocess.run(
                    [
                        rustc_bin,
                        "--crate-type",
                        "lib",
                        "--edition",
                        "2021",
                        "--emit=metadata",
                        "-o",
                        str(rmeta_file),
                        str(rs_file),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                compiled = proc.returncode == 0
                if compiled:
                    compile_ok += 1

            samples.append(
                {
                    "name": task["name"],
                    "code": fn_code,
                    "syntax_ok": st_ok,
                    "pattern_ok": pat_ok,
                    "compiled": compiled,
                }
            )

    n = max(1, len(RUST_COMPLETION_TASKS))
    return {
        "syntax_rate": syntax_ok / n,
        "pattern_rate": pattern_ok / n,
        "rustc_available": rustc_bin is not None,
        "rustc_compile_rate": (compile_ok / n) if rustc_bin is not None else None,
        "samples": samples,
    }


def run_ru_grammar_benchmark(
    model,
    tokenizer: ByteBPETokenizer,
    device: torch.device | None = None,
) -> dict[str, Any]:
    dev = device or next(model.parameters()).device
    heldout = _eval_heldout(model, tokenizer, list(RU_HELDOUT_TEXTS), dev)
    pairs = _eval_minimal_pairs(model, tokenizer, RU_GRAMMAR_PAIRS, dev)
    gen = _eval_ru_generation(model, tokenizer, dev)
    return {
        "suite": "ru_grammar",
        "heldout": heldout,
        "minimal_pairs": pairs,
        "generation": gen,
    }


def run_rust_coding_benchmark(
    model,
    tokenizer: ByteBPETokenizer,
    device: torch.device | None = None,
) -> dict[str, Any]:
    dev = device or next(model.parameters()).device
    heldout = _eval_heldout(model, tokenizer, list(RUST_HELDOUT_SNIPPETS), dev)
    pairs = _eval_minimal_pairs(model, tokenizer, RUST_SYNTAX_PAIRS, dev)
    comp = _eval_rust_completions(model, tokenizer, dev)
    return {
        "suite": "rust_coding",
        "heldout": heldout,
        "minimal_pairs": pairs,
        "completion": comp,
    }


def evaluate_model_benchmarks(
    model,
    tokenizer: ByteBPETokenizer,
    suite: str = "all",
    device: torch.device | None = None,
) -> dict[str, Any]:
    rep = model.parameter_report() if hasattr(model, "parameter_report") else {}
    out: dict[str, Any] = {
        "model_class": model.__class__.__name__,
        "total_params": int(rep.get("total", sum(p.numel() for p in model.parameters()))),
        "active_params": int(
            rep.get("active_stem_plus_cortex", sum(p.numel() for p in model.parameters()))
        ),
    }
    if suite in ("all", "ru"):
        out["ru_grammar"] = run_ru_grammar_benchmark(model, tokenizer, device=device)
    if suite in ("all", "rust"):
        out["rust_coding"] = run_rust_coding_benchmark(model, tokenizer, device=device)
    return out


def format_benchmark_comparison(results: list[dict[str, Any]]) -> str:
    """Format one or more evaluated models into a readable side-by-side summary."""
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("HuesV2 Benchmark Report (RU Literacy + Rust Coding)")
    lines.append("=" * 84)
    for res in results:
        label = res.get("label", res["model_class"])
        lines.append(
            f"\n[{label}] arch={res['model_class']} | "
            f"total={res['total_params']:,} | active={res['active_params']:,}"
        )
        if "train_summary" in res:
            ts = res["train_summary"]
            lines.append(
                f"  Train: steps={ts['steps']} | {ts['tokens_per_sec']:.1f} tok/s | "
                f"loss {ts['initial_loss']:.3f}->{ts['final_loss']:.3f} | "
                f"elapsed={ts.get('elapsed_sec', 0.0):.1f}s"
            )
        if "ru_grammar" in res:
            ru = res["ru_grammar"]
            h = ru["heldout"]
            mp = ru["minimal_pairs"]
            g = ru["generation"]
            lines.append(
                f"  [1] RU Grammar & Literacy: "
                f"PPL={h['ppl']:.2f} (BPB={h['bpb']:.3f}) | "
                f"Pairs={mp['accuracy']*100:.1f}% ({mp['correct']}/{mp['total']}) | "
                f"Gen Cyr={g['cyrillic_ratio']*100:.0f}% Distinct2={g['distinct_2']:.2f} KW={g['keyword_rate']*100:.0f}%"
            )
            cat_str = " ".join(f"{k}={v*100:.0f}%" for k, v in mp["by_category"].items())
            lines.append(f"      Categories: {cat_str}")
        if "rust_coding" in res:
            rs = res["rust_coding"]
            h = rs["heldout"]
            mp = rs["minimal_pairs"]
            c = rs["completion"]
            rustc_txt = (
                f"rustc={c['rustc_compile_rate']*100:.0f}%"
                if c["rustc_available"] and c["rustc_compile_rate"] is not None
                else "rustc=n/a"
            )
            lines.append(
                f"  [2] Rust Coding:           "
                f"PPL={h['ppl']:.2f} (BPB={h['bpb']:.3f}) | "
                f"Pairs={mp['accuracy']*100:.1f}% ({mp['correct']}/{mp['total']}) | "
                f"Syntax={c['syntax_rate']*100:.0f}% Pattern={c['pattern_rate']*100:.0f}% {rustc_txt}"
            )
            cat_str = " ".join(f"{k}={v*100:.0f}%" for k, v in mp["by_category"].items())
            lines.append(f"      Categories: {cat_str}")

    if len(results) >= 2:
        a, b = results[0], results[1]
        lines.append("\n--- Head-to-Head Summary ---")
        if "ru_grammar" in a and "ru_grammar" in b:
            pa, pb = a["ru_grammar"]["heldout"]["ppl"], b["ru_grammar"]["heldout"]["ppl"]
            aa, ab = a["ru_grammar"]["minimal_pairs"]["accuracy"], b["ru_grammar"]["minimal_pairs"]["accuracy"]
            lines.append(
                f"  RU Grammar:  {a.get('label', 'A')} PPL={pa:.2f} / Acc={aa*100:.1f}%  vs  "
                f"{b.get('label', 'B')} PPL={pb:.2f} / Acc={ab*100:.1f}%"
            )
        if "rust_coding" in a and "rust_coding" in b:
            pa, pb = a["rust_coding"]["heldout"]["ppl"], b["rust_coding"]["heldout"]["ppl"]
            aa, ab = a["rust_coding"]["minimal_pairs"]["accuracy"], b["rust_coding"]["minimal_pairs"]["accuracy"]
            lines.append(
                f"  Rust Coding: {a.get('label', 'A')} PPL={pa:.2f} / Acc={aa*100:.1f}%  vs  "
                f"{b.get('label', 'B')} PPL={pb:.2f} / Acc={ab*100:.1f}%"
            )
    lines.append("=" * 84)
    return "\n".join(lines)
