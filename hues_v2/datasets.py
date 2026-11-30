"""Balanced dataset builder and open corpus fetchers for Russian literacy & Rust coding."""

import hashlib
import io
import json
from pathlib import Path
import random
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from .benchmark import get_benchmark_forbidden_texts
from .data_huesos import (
    CorpusChunk,
    build_huesos_qa_chunks,
    chunk_markdown,
    chunk_rust,
    collect_huesos_corpus,
    is_hex_table_noisy,
)

# ---------------------------------------------------------------------------
# Built-in clean Russian language, literacy, dialogue & general knowledge corpus
# (strictly disjoint from benchmark eval items)
# ---------------------------------------------------------------------------

BUILTIN_RU_DOCS: tuple[dict[str, str], ...] = (
    # Живые диалоги и инструкции на чистом русском
    {
        "rel_path": "builtin/ru/dialogue_01.md",
        "text": "<user> Привет! Расскажи, как ты устроен и что умеешь делать. <assistant> Привет! Я локальная нейросетевая модель. В моей архитектуре есть невербальный ассоциативный Ствол для понимания темы и Кора с разреженными экспертами, которые обрабатывают речь и код.",
    },
    {
        "rel_path": "builtin/ru/dialogue_02.md",
        "text": "<user> Объясни простым языком, как процессор исполняет команды программы. <assistant> Процессор работает циклами: сначала он считывает инструкцию из памяти по адресу счётчика, затем декодирует её, выполняет вычисление в регистрах и записывает результат обратно.",
    },
    {
        "rel_path": "builtin/ru/dialogue_03.md",
        "text": "<user> Почему маленькая нейросеть иногда путается и повторяет одни и те же слова? <assistant> Это происходит из-за нехватки разнообразных примеров при обучении или слишком сильной жадности при выборе следующего слова. Помогают чистый сбалансированный корпус и запрет на повтор коротких фраз.",
    },
    {
        "rel_path": "builtin/ru/dialogue_04.md",
        "text": "<user> Что лучше учить новичку: алгоритмы или сразу синтаксис конкретного языка? <assistant> Базовый синтаксис стоит освоить за пару недель, чтобы писать простые программы, а затем сразу изучать структуры данных и алгоритмы на практических задачах.",
    },
    {
        "rel_path": "builtin/ru/dialogue_05.md",
        "text": "<user> Как не перепутать оперативную память с постоянным накопителем? <assistant> Оперативная память работает в тысячи раз быстрее диска, но очищается сразу после выключения питания. Твердотельный накопитель хранит файлы и программы постоянно, даже когда компьютер обесточен.",
    },
    {
        "rel_path": "builtin/ru/dialogue_06.md",
        "text": "<user> В чём польза ведения заметок во время чтения сложных книг? <assistant> Когда ты пересказываешь прочитанную мысль своими словами, мозг проверяет понимание. Короткие заметки помогают быстрее находить связи между идеями спустя месяцы.",
    },
    {
        "rel_path": "builtin/ru/dialogue_07.md",
        "text": "<user> Как правильно организовать рабочий день, чтобы не уставать к обеду? <assistant> Разбивай крупные задачи на короткие отрезки по сорок минут с пятиминутными перерывами. Самую сложную работу лучше выполнять утром, пока голова свежая.",
    },
    {
        "rel_path": "builtin/ru/dialogue_08.md",
        "text": "<user> Зачем в компьютерах нужен кэш первого и второго уровня? <assistant> Кэш находится прямо внутри кристалла процессора рядом с ядрами. Он хранит самые частые данные и инструкции, чтобы не ждать долгого обращения к внешней оперативной памяти.",
    },
    {
        "rel_path": "builtin/ru/dialogue_09.md",
        "text": "<user> Почему вода кипит на высокой горе при более низкой температуре? <assistant> На большой высоте атмосферное давление заметно падает. Молекулам воды требуется меньше тепловой энергии, чтобы преодолеть внешнее давление и перейти в пар.",
    },
    {
        "rel_path": "builtin/ru/dialogue_10.md",
        "text": "<user> Чем отличается компилятор от интерпретатора? <assistant> Компилятор заранее переводит весь исходный код в машинные инструкции, создавая быстрый исполняемый файл. Интерпретатор читает и выполняет инструкции по ходу работы программы.",
    },
    {
        "rel_path": "builtin/ru/dialogue_11.md",
        "text": "<user> Расскажи кратко про принцип работы файловой системы. <assistant> Файловая система организует блоки данных на диске в понятные каталоги и файлы, хранит права доступа, размеры, время изменения и следит за целостностью таблиц размещения.",
    },
    {
        "rel_path": "builtin/ru/dialogue_12.md",
        "text": "<user> Какую книгу по программированию ты бы посоветовал прочитать первой? <assistant> Для системного мышления полезно прочитать классические руководства по архитектуре ЭВМ и официальный учебник по Rust: там хорошо показаны работа памяти и безопасность данных.",
    },
    # Правила русской грамотности, орфографии и пунктуации с примерами
    {
        "rel_path": "builtin/ru/grammar_01.md",
        "text": "<user> Как легко проверять окончания -тся и -ться в глаголах? <assistant> Задай вопрос к глаголу. Если в вопросе есть мягкий знак («что делать?», «что сделать?»), то пишется -ться: нужно учиться, пора возвращаться. Если мягкого знака в вопросе нет («что делает?», «что сделает?»), пиши -тся: он учится, поезд отправляется.",
    },
    {
        "rel_path": "builtin/ru/grammar_02.md",
        "text": "<user> В каких словах-исключениях пишется две буквы Н? <assistant> В суффиксе -ян- обычно пишется одна буква н (глиняный, серебряный, кожаный), но слова стеклянный, оловянный и деревянный пишутся с двумя нн. Также с одной н пишется слово ветреный, а с приставкой — безветренный.",
    },
    {
        "rel_path": "builtin/ru/grammar_03.md",
        "text": "<user> Как правильно: «надеть шапку» или «одеть шапку»? <assistant> Надевают вещь на себя или на кого-то (надеть пальто, надеть перчатки, надеть очки), а одевают — человека или куклу (одеть ребёнка на прогулку, одеть малыша тепло).",
    },
    {
        "rel_path": "builtin/ru/grammar_04.md",
        "text": "<user> Какой падеж нужен после предлогов «согласно», «благодаря» и «вопреки»? <assistant> Предлоги согласно, благодаря, вопреки и наперекор требуют дательного падежа: согласно расписанию, благодаря упорному труду, вопреки сильной буре, наперекор обстоятельствам.",
    },
    {
        "rel_path": "builtin/ru/grammar_05.md",
        "text": "<user> Когда пишется «в течение», а когда «в течении»? <assistant> Если речь идёт о времени («в течение дня», «в течение часа», «в течение года»), на конце всегда пишется буква е. Буква и пишется только тогда, когда слово обозначает поток воды: в течении быстрой реки показались камни.",
    },
    {
        "rel_path": "builtin/ru/grammar_06.md",
        "text": "<user> Как пишется «не» с глаголами и почему важно это помнить? <assistant> Частица «не» с глаголами почти всегда пишется раздельно: не был, не знал, не мог, не видел, не торопился. Исключения составляют только глаголы, которые без «не» не употребляются: негодовать, ненавидеть, недоумевать.",
    },
    {
        "rel_path": "builtin/ru/grammar_07.md",
        "text": "<user> Чем отличаются союзы «чтобы» и «несмотря на» от сочетаний с предлогами? <assistant> Союз «чтобы» пишется слитно, когда выражает цель: нужно тренироваться, чтобы стать сильнее. Предлог «несмотря на» тоже пишется слитно в значении уступки («несмотря на холод»), а «не смотря» раздельно — когда речь о взгляде глазами.",
    },
    {
        "rel_path": "builtin/ru/grammar_08.md",
        "text": "В русском языке глаголы несовершенного вида отвечают на вопрос «что делать?» и описывают длительный процесс: читать, решать, строить, наблюдать. Глаголы совершенного вида отвечают на вопрос «что сделать?» и обозначают завершённое действие: прочитать, решить, построить, проверить.",
    },
    {
        "rel_path": "builtin/ru/grammar_09.md",
        "text": "Сложноподчинённое предложение состоит из главной части и зависимой придаточной части, которые разделяются запятой. Например: «Инженер проверил логи, чтобы убедиться в отсутствии ошибок», или «Книга, которую мне посоветовали друзья, оказалась увлекательной».",
    },
    {
        "rel_path": "builtin/ru/grammar_10.md",
        "text": "При согласовании существительных важно следить за формой родительного падежа множественного числа: пять килограммов яблок, много помидоров и апельсинов, пара чистых носков, но несколько пар сапог и валенок. Поездка в другой город требует правильной формы глагола: поезжай прямо, а не «ехай».",
    },
    # Живая художественная и научно-популярная русская проза (разнообразная лексика)
    {
        "rel_path": "builtin/ru/prose_01.md",
        "text": "Над тихим полем сгущались прохладные сумерки. В траве уже звенели первые кузнечики, а вдалеке за рощей зажглись тёплые окна деревенских домов. Воздух пах свежим сеном, смолой и вечерней росой.",
    },
    {
        "rel_path": "builtin/ru/prose_02.md",
        "text": "Горный ручей весело прыгал по серым валунам, разбиваясь на сотни прозрачных брызг. У самого берега наклонились тонкие берёзы, чьи листья тихо шелестели под порывами лёгкого северного ветра.",
    },
    {
        "rel_path": "builtin/ru/prose_03.md",
        "text": "В просторном зале старой библиотеки пахло бумагой и деревянными стеллажами. На длинных дубовых столах горели зелёные настольные лампы, освещая толстые словари, справочники и аккуратные тетради студентов.",
    },
    {
        "rel_path": "builtin/ru/prose_04.md",
        "text": "Зимнее утро встретило город хрустящим снегом и ярким, но совсем не греющим солнцем. Прохожие спешили по делам, пряча лица в высокие шарфы, а над крышами тянулись тонкие белые столбы дыма.",
    },
    {
        "rel_path": "builtin/ru/prose_05.md",
        "text": "Морской маяк стоял на краю высокого скалистого мыса. Каждые десять секунд его мощный луч скользил по тёмным волнам, указывая кораблям безопасный проход мимо подводных рифов к тихой гавани.",
    },
    {
        "rel_path": "builtin/ru/prose_06.md",
        "text": "Весной талая вода наполнила овраги и превратила маленькую речку в широкий бурный поток. На прогретых солнцем пригорках появилась первая ярко-зелёная трава, а в ветвях деревьев запели вернувшиеся скворцы.",
    },
    {
        "rel_path": "builtin/ru/science_01.md",
        "text": "Земная атмосфера представляет собой сложную газовую оболочку, состоящую в основном из азота и кислорода. Она защищает поверхность планеты от жёсткого солнечного излучения, сглаживает суточные перепады температур и позволяет воде существовать в жидком виде.",
    },
    {
        "rel_path": "builtin/ru/science_02.md",
        "text": "Электрический ток в металлических проводниках возникает благодаря направленному движению свободных электронов под действием электрического поля. Чем меньше сопротивление материала и ниже его температура, тем легче проходит заряд.",
    },
    {
        "rel_path": "builtin/ru/science_03.md",
        "text": "Хеш-таблица позволяет находить значение по ключу почти за постоянное время. Специальная хеш-функция преобразует ключ в числовой индекс массива, а коллизии разрешаются через цепочки элементов или открытую адресацию.",
    },
    {
        "rel_path": "builtin/ru/science_04.md",
        "text": "Архитектура нейронных сетей основана на последовательном преобразовании числовых векторов с помощью линейных слоёв и нелинейных функций активации. В процессе обучения градиентный спуск постепенно подстраивает веса так, чтобы ошибка предсказания уменьшалась.",
    },
    {
        "rel_path": "builtin/ru/science_05.md",
        "text": "Механизм внимания позволяет модели напрямую связывать далёкие слова в одном предложении. Каждая позиция формирует запрос и сравнивает его с ключами всех предыдущих позиций, чтобы взвесить наиболее важный контекст.",
    },
    {
        "rel_path": "builtin/ru/science_06.md",
        "text": "Обычная сортировка слиянием делит массив пополам до отдельных элементов, а затем аккуратно объединяет отсортированные половины. Такой подход гарантирует сложность O(N log N) даже в самом неблагоприятном случае.",
    },
    {
        "rel_path": "builtin/ru/science_07.md",
        "text": "Разреженные модели смеси экспертов экономят вычислительные ресурсы тем, что на каждый входной токен активируют лишь малую долю нейронов. Маршрутизатор выбирает пару подходящих экспертов, оставляя остальные блоки неактивными.",
    },
    {
        "rel_path": "builtin/ru/science_08.md",
        "text": "Хорошо написанный код должен быть понятным не только компилятору, но и человеку, который откроет его через год. Чёткие имена переменных, небольшие функции и явная обработка крайних случаев экономят недели отладки.",
    },
    {
        "rel_path": "builtin/ru/science_09.md",
        "text": "Солнечная система включает восемь крупных планет, десятки спутников, пояс астероидов и множество комет. Ближайшие к Солнцу планеты сложены из плотных горных пород и металлов, а дальние гиганты состоят преимущественно из водорода, гелия и льда.",
    },
    {
        "rel_path": "builtin/ru/science_10.md",
        "text": "Фотосинтез позволяет зелёным растениям преобразовывать энергию солнечного света в химическую энергию органических веществ. Из углекислого газа и воды в хлоропластах образуются сахара, а в воздух выделяется необходимый для дыхания кислород.",
    },
    {
        "rel_path": "builtin/ru/everyday_01.md",
        "text": "<user> Как приготовить вкусный утренний омлет, чтобы он получился пышным? <assistant> Взбей три яйца с тремя столовыми ложками молока и щепоткой соли, но не до пены, а просто до однородности. Вылей смесь на слегка разогретую сковороду со сливочным маслом, накрой крышкой и готовь на слабом огне пять минут.",
    },
    {
        "rel_path": "builtin/ru/everyday_02.md",
        "text": "<user> Что делать, если потерял концентрацию и мысли постоянно разбегаются? <assistant> Закрой лишние вкладки в браузере, отложи телефон подальше и сформулируй на бумаге ровно одну конкретную задачу на ближайшие двадцать минут. После этого станет гораздо проще войти в рабочий ритм.",
    },
    {
        "rel_path": "builtin/ru/everyday_03.md",
        "text": "<user> Почему старые книги полезно читать даже человеку технических профессий? <assistant> Хорошая литература расширяет словарный запас, учит ясно выражать сложные мысли и развивает внимание к деталям. Человек, который грамотно пишет и рассуждает, точнее формулирует и технические задачи.",
    },
    {
        "rel_path": "builtin/ru/everyday_04.md",
        "text": "<user> Объясни, как работает двоичная система счисления. <assistant> В привычной десятичной системе мы используем десять цифр от нуля до девяти, а в двоичной — только две: ноль и единицу. Каждый следующий разряд слева увеличивает вес в два раза, что идеально подходит для транзисторов с двумя состояниями.",
    },
    {
        "rel_path": "builtin/ru/everyday_05.md",
        "text": "<user> Какие ошибки чаще всего делают при изучении нового языка программирования? <assistant> Многие часами смотрят видеоуроки, но почти ничего не пишут руками. Намного эффективнее сразу собирать маленькие рабочие проекты, ловить ошибки компилятора и разбираться, почему они возникли.",
    },
    {
        "rel_path": "builtin/ru/everyday_06.md",
        "text": "<user> Чем отличается температура воздуха от ощущаемой температуры? <assistant> Ветер быстро сдувает тонкий слой тёплого воздуха вокруг кожи, а высокая влажность мешает испарению пота или усиливает ощущение холода. Поэтому в сырую ветреную погоду пять градусов тепла ощущаются как лёгкий мороз.",
    },
)

# ---------------------------------------------------------------------------
# Built-in clean idiomatic Rust & Q&A corpus (disjoint from benchmark eval items)
# ---------------------------------------------------------------------------

BUILTIN_RUST_DOCS: tuple[dict[str, str], ...] = (
    {
        "rel_path": "builtin/rust/basics_01.rs",
        "text": """// file: builtin/rust/basics_01.rs
/// Compute arithmetic mean of a non-empty u64 slice without overflow in small steps.
pub fn mean_u64(values: &[u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    let total: u128 = values.iter().map(|&v| v as u128).sum();
    Some((total / values.len() as u128) as u64)
}""",
    },
    {
        "rel_path": "builtin/rust/basics_02.rs",
        "text": """// file: builtin/rust/basics_02.rs
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stats {
    pub count: usize,
    pub min: i64,
    pub max: i64,
}

impl Stats {
    pub fn from_slice(nums: &[i64]) -> Option<Self> {
        let (&first, rest) = nums.split_first()?;
        let mut min = first;
        let mut max = first;
        for &val in rest {
            if val < min {
                min = val;
            }
            if val > max {
                max = val;
            }
        }
        Some(Self { count: nums.len(), min, max })
    }
}""",
    },
    {
        "rel_path": "builtin/rust/result_03.rs",
        "text": """// file: builtin/rust/result_03.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigError {
    MissingEquals,
    EmptyKey,
    InvalidPort,
}

pub fn parse_port_entry(line: &str) -> Result<(&str, u16), ConfigError> {
    let pos = line.find('=').ok_or(ConfigError::MissingEquals)?;
    let key = line[..pos].trim();
    if key.is_empty() {
        return Err(ConfigError::EmptyKey);
    }
    let val_str = line[pos + 1..].trim();
    let port: u16 = val_str.parse().map_err(|_| ConfigError::InvalidPort)?;
    Ok((key, port))
}""",
    },
    {
        "rel_path": "builtin/rust/ring_04.rs",
        "text": """// file: builtin/rust/ring_04.rs
pub struct RingBuffer<T: Copy + Default, const CAP: usize> {
    data: [T; CAP],
    head: usize,
    tail: usize,
    len: usize,
}

impl<T: Copy + Default, const CAP: usize> RingBuffer<T, CAP> {
    pub fn new() -> Self {
        Self {
            data: [T::default(); CAP],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    pub fn push(&mut self, item: T) -> Result<(), T> {
        if self.len == CAP || CAP == 0 {
            return Err(item);
        }
        self.data[self.tail] = item;
        self.tail = (self.tail + 1) % CAP;
        self.len += 1;
        Ok(())
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let item = self.data[self.head];
        self.head = (self.head + 1) % CAP;
        self.len -= 1;
        Some(item)
    }
}""",
    },
    {
        "rel_path": "builtin/rust/traits_05.rs",
        "text": """// file: builtin/rust/traits_05.rs
pub trait Checksum {
    fn update(&mut self, bytes: &[u8]);
    fn finish(&self) -> u32;
}

pub struct Fnv1a {
    hash: u32,
}

impl Default for Fnv1a {
    fn default() -> Self {
        Self { hash: 0x811c_9dc5 }
    }
}

impl Checksum for Fnv1a {
    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash ^= b as u32;
            self.hash = self.hash.wrapping_mul(0x0100_0193);
        }
    }

    fn finish(&self) -> u32 {
        self.hash
    }
}""",
    },
    {
        "rel_path": "builtin/rust/iter_06.rs",
        "text": """// file: builtin/rust/iter_06.rs
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

pub fn count_ascii_words(text: &str) -> usize {
    text.split_whitespace().filter(|w| w.is_ascii()).count()
}

pub fn normalize_spaces(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for (idx, word) in input.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}""",
    },
    {
        "rel_path": "builtin/rust/enum_07.rs",
        "text": """// file: builtin/rust/enum_07.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameState {
    Free,
    Allocated { pid: u32 },
    Reserved,
}

impl FrameState {
    pub fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }

    pub fn owner_pid(self) -> Option<u32> {
        match self {
            Self::Allocated { pid } => Some(pid),
            Self::Free | Self::Reserved => None,
        }
    }
}""",
    },
    {
        "rel_path": "builtin/rust/bits_08.rs",
        "text": """// file: builtin/rust/bits_08.rs
pub struct BitSet64 {
    bits: u64,
}

impl BitSet64 {
    pub const fn empty() -> Self {
        Self { bits: 0 }
    }

    pub fn set(&mut self, idx: u32) {
        if idx < 64 {
            self.bits |= 1u64 << idx;
        }
    }

    pub fn clear(&mut self, idx: u32) {
        if idx < 64 {
            self.bits &= !(1u64 << idx);
        }
    }

    pub fn contains(&self, idx: u32) -> bool {
        idx < 64 && (self.bits & (1u64 << idx)) != 0
    }

    pub fn first_zero(&self) -> Option<u32> {
        let inv = !self.bits;
        if inv == 0 { None } else { Some(inv.trailing_zeros()) }
    }
}""",
    },
    {
        "rel_path": "builtin/rust/qa_09.md",
        "text": "<user> Напиши безопасную функцию на Rust для поиска второго по величине числа в срезе. <assistant> Вот аккуратная реализация без паник и сортировки всего массива:\n```rust\npub fn second_largest(nums: &[i64]) -> Option<i64> {\n    let mut first: Option<i64> = None;\n    let mut second: Option<i64> = None;\n    for &x in nums {\n        match first {\n            None => first = Some(x),\n            Some(top) if x > top => {\n                second = first;\n                first = Some(x);\n            }\n            Some(top) if x < top => {\n                if second.map_or(true, |s| x > s) {\n                    second = Some(x);\n                }\n            }\n            _ => {}\n        }\n    }\n    second\n}\n```",
    },
    {
        "rel_path": "builtin/rust/qa_10.md",
        "text": "<user> В чём ключевое правило заимствования (borrowing) в Rust? <assistant> В каждый момент времени на одни и те же данные может существовать либо сколько угодно неизменяемых ссылок `&T`, либо ровно одна изменяемая ссылка `&mut T`. Это гарантирует отсутствие гонок данных ещё на этапе компиляции без сборщика мусора.",
    },
    {
        "rel_path": "builtin/rust/qa_11.md",
        "text": "<user> Как в Rust работает оператор `?` для обработки ошибок? <assistant> Оператор `?` разворачивает `Ok(val)` или `Some(val)` и продолжает выполнение, а при `Err(e)` или `None` сразу возвращает ошибку из текущей функции с автоматическим преобразованием типа через трейт `From`.",
    },
    {
        "rel_path": "builtin/rust/qa_12.md",
        "text": "<user> Покажи пример простого no_std буфера фиксированного размера на Rust. <assistant> Для `no_std` окружения удобно использовать обобщённый массив с const generic длиной:\n```rust\npub struct ScratchBuf<const N: usize> {\n    bytes: [u8; N],\n    used: usize,\n}\n\nimpl<const N: usize> ScratchBuf<N> {\n    pub const fn new() -> Self {\n        Self { bytes: [0; N], used: 0 }\n    }\n\n    pub fn append(&mut self, src: &[u8]) -> usize {\n        let avail = N.saturating_sub(self.used);\n        let n = avail.min(src.len());\n        self.bytes[self.used..self.used + n].copy_from_slice(&src[..n]);\n        self.used += n;\n        n\n    }\n}\n```",
    },
    {
        "rel_path": "builtin/rust/drop_13.rs",
        "text": """// file: builtin/rust/drop_13.rs
pub struct ScopeFlag<'a> {
    flag: &'a mut bool,
}

impl<'a> ScopeFlag<'a> {
    pub fn enter(flag: &'a mut bool) -> Self {
        *flag = true;
        Self { flag }
    }
}

impl Drop for ScopeFlag<'_> {
    fn drop(&mut self) {
        *self.flag = false;
    }
}""",
    },
    {
        "rel_path": "builtin/rust/slice_14.rs",
        "text": """// file: builtin/rust/slice_14.rs
pub fn dedup_sorted(items: &mut Vec<i32>) {
    if items.len() <= 1 {
        return;
    }
    let mut write = 1usize;
    for read in 1..items.len() {
        if items[read] != items[write - 1] {
            items[write] = items[read];
            write += 1;
        }
    }
    items.truncate(write);
}

#[cfg(test)]
mod tests {
    use super::dedup_sorted;

    #[test]
    fn dedup_works() {
        let mut v = vec![1, 1, 2, 3, 3, 3, 4];
        dedup_sorted(&mut v);
        assert_eq!(v, vec![1, 2, 3, 4]);
    }
}""",
    },
)


def _cyrillic_fraction(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if ("а" <= c.lower() <= "я") or c.lower() == "ё")
    return cyr / len(letters)


def _is_russian_dominant(text: str, rel_path: str = "", kind: str = "") -> bool:
    if kind in ("qa", "ru") or rel_path.startswith("builtin/ru/"):
        if kind == "qa" and "```rust" in text:
            return False
        return _cyrillic_fraction(text) >= 0.45
    return _cyrillic_fraction(text) >= 0.60


def clean_ru_text(raw: str) -> str:
    """Normalize whitespace and drop citation clutter from fetched Russian prose."""
    text = re.sub(r"\[\d+\]", "", raw)
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(("==", "См. также", "Примечания", "Литература", "Ссылки", "Категория:")):
            break
        lines.append(s)
    return "\n".join(lines).strip()


def dedup_repeated_lines(text: str, max_line_repeats: int = 1, min_line_len: int = 20) -> str:
    """
    Collapse repeated long lines (e.g. song choruses or noisy log loops) inside a single
    document so small models do not learn degenerate chorus loops.
    """
    counts: dict[str, int] = {}
    kept: list[str] = []
    for ln in text.splitlines():
        norm = " ".join(ln.split()).lower()
        if len(norm) >= min_line_len:
            cnt = counts.get(norm, 0) + 1
            counts[norm] = cnt
            if cnt > max_line_repeats:
                continue
        kept.append(ln)
    return "\n".join(kept).strip()


def _format_hf_chat_row(row: dict) -> str:
    """Extract <user>/<assistant> dialogue text from common HuggingFace chat/instruct schemas."""
    turns = row.get("messages") or row.get("conversations")
    if isinstance(turns, list) and turns:
        parts: list[str] = []
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            role_raw = str(turn.get("role") or turn.get("from") or "").strip().lower()
            content = str(turn.get("content") or turn.get("value") or turn.get("text") or "").strip()
            if not content:
                continue
            if role_raw in ("system", "sys"):
                parts.append(f"<system> {content}")
            elif role_raw in ("user", "human", "prompter"):
                parts.append(f"<user> {content}")
            elif role_raw in ("assistant", "gpt", "bot", "model"):
                parts.append(f"<assistant> {content}")
        if parts and "<assistant>" in " ".join(parts):
            return " ".join(parts)

    instr = str(row.get("instruction") or row.get("prompt") or row.get("question") or row.get("user") or "").strip()
    inp = str(row.get("input") or "").strip()
    out = str(row.get("output") or row.get("response") or row.get("answer") or row.get("assistant") or "").strip()
    if instr and out:
        q = f"{instr}\n{inp}".strip() if inp else instr
        return f"<user> {q} <assistant> {out}"

    txt = str(row.get("text") or "").strip()
    return txt


def fetch_hf_corpus(
    repo_spec: str,
    kind: str = "ru",
    target_chunks: int = 10000,
    max_chars: int = 1600,
    split: str = "train",
) -> list[CorpusChunk]:
    """
    Stream open corpora from HuggingFace `datasets` (installed out-of-the-box in Google Colab).
    Supports 'owner/dataset' or 'owner/dataset:config_name' and kinds: 'ru', 'chat', 'rust'.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` package is required for --download-hf-* "
            "(preinstalled in Google Colab, or install via `pip install datasets`)."
        ) from exc

    if ":" in repo_spec:
        repo_id, cfg_name = repo_spec.split(":", 1)
    else:
        repo_id, cfg_name = repo_spec, None

    ds_kwargs = {"split": split, "streaming": True}
    ds = load_dataset(repo_id, cfg_name, **ds_kwargs) if cfg_name else load_dataset(repo_id, **ds_kwargs)

    chunks: list[CorpusChunk] = []
    for idx, row in enumerate(ds):
        if len(chunks) >= target_chunks:
            break
        if not isinstance(row, dict):
            continue

        if kind == "chat":
            txt = _format_hf_chat_row(row)
            if len(txt) < 24 or "<assistant>" not in txt:
                continue
            if _cyrillic_fraction(txt) < 0.35 and "```rust" not in txt:
                continue
            if len(txt) <= max_chars:
                chunks.append(CorpusChunk(rel_path=f"hf/{repo_id}/{idx}", kind="qa", text=txt))
            else:
                # Trim cleanly without exceeding max_chars by too much
                chunks.append(CorpusChunk(rel_path=f"hf/{repo_id}/{idx}", kind="qa", text=txt[:max_chars].strip()))
        elif kind == "rust":
            raw_code = str(row.get("content") or row.get("code") or row.get("text") or "")
            if not raw_code.strip() or is_hex_table_noisy(raw_code):
                continue
            rel = str(row.get("path") or row.get("rel_path") or f"hf/{repo_id}/item_{idx}.rs")
            if not rel.endswith(".rs"):
                rel = f"{rel}.rs"
            chunks.extend(chunk_rust(rel, raw_code, max_chars=max_chars))
        else:
            raw_txt = clean_ru_text(str(row.get("text") or row.get("content") or row.get("article") or ""))
            if len(raw_txt) < 160 or _cyrillic_fraction(raw_txt) < 0.60:
                continue
            buf = ""
            for para in re.split(r"\n\s*\n", raw_txt):
                p = para.strip()
                if not p:
                    continue
                if len(p) > max_chars:
                    if buf:
                        if _cyrillic_fraction(buf) >= 0.60:
                            chunks.append(CorpusChunk(rel_path=f"hf/{repo_id}/{idx}.txt", kind="ru", text=buf))
                        buf = ""
                    for s in range(0, len(p), max_chars):
                        part = p[s : s + max_chars].strip()
                        if len(part) >= 140 and _cyrillic_fraction(part) >= 0.60:
                            chunks.append(CorpusChunk(rel_path=f"hf/{repo_id}/{idx}.txt", kind="ru", text=part))
                            if len(chunks) >= target_chunks:
                                break
                elif len(buf) + len(p) + 2 <= max_chars:
                    buf = f"{buf}\n\n{p}" if buf else p
                else:
                    if len(buf) >= 140 and _cyrillic_fraction(buf) >= 0.60:
                        chunks.append(CorpusChunk(rel_path=f"hf/{repo_id}/{idx}.txt", kind="ru", text=buf))
                    buf = p
                if len(chunks) >= target_chunks:
                    break
            if buf and len(buf) >= 140 and len(chunks) < target_chunks and _cyrillic_fraction(buf) >= 0.60:
                chunks.append(CorpusChunk(rel_path=f"hf/{repo_id}/{idx}.txt", kind="ru", text=buf))

        if len(chunks) % 1000 == 0 and len(chunks) > 0:
            print(f"  [hf-{kind}] streamed {len(chunks):,}/{target_chunks:,} chunks from {repo_spec}...", flush=True)

    return chunks[:target_chunks]


def fetch_wikipedia_ru(
    target_chunks: int = 200,
    max_chars: int = 1200,
    timeout: float = 15.0,
) -> list[CorpusChunk]:
    """
    Fetch clean Russian encyclopedia paragraphs from Russian Wikipedia Action API.
    Uses exintro=1&exlimit=20 so all 20 random articles in a batch return extracts.
    """
    chunks: list[CorpusChunk] = []
    headers = {"User-Agent": "HuesV2DatasetBuilder/1.0 (+https://github.com/seee1313/HuesV1-)"}
    max_requests = max(20, (target_chunks + 3) // 4)
    seen_titles: set[str] = set()

    for _ in range(max_requests):
        if len(chunks) >= target_chunks:
            break
        url = (
            "https://ru.wikipedia.org/w/api.php?"
            "action=query&generator=random&grnnamespace=0&grnlimit=20"
            "&prop=extracts&exintro=1&exlimit=20&explaintext=1&format=json"
        )
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            break

        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            title = str(page.get("title", "")).strip()
            extract = clean_ru_text(str(page.get("extract", "")))
            if not title or title in seen_titles or len(extract) < 160:
                continue
            if _cyrillic_fraction(extract) < 0.65:
                continue
            seen_titles.add(title)
            for start in range(0, len(extract), max_chars):
                part = extract[start : start + max_chars].strip()
                if len(part) >= 140 and _cyrillic_fraction(part) >= 0.60:
                    chunks.append(
                        CorpusChunk(
                            rel_path=f"wiki/ru/{title}.txt",
                            kind="ru",
                            text=part,
                        )
                    )
                    if len(chunks) % 200 == 0:
                        print(f"  [wiki-ru] fetched {len(chunks)}/{target_chunks} chunks...", flush=True)
                    if len(chunks) >= target_chunks:
                        return chunks
    return chunks


def fetch_rust_github_repo(
    repo_slug: str = "rust-lang/rustlings",
    max_chunks: int = 500,
    max_chars: int = 1600,
    timeout: float = 30.0,
) -> list[CorpusChunk]:
    """
    Download a public GitHub Rust repository zipball via codeload.github.com
    and extract filtered, structurally chunked .rs / .md snippets.
    """
    if "/" not in repo_slug:
        raise ValueError(f"Expected 'owner/repo', got: {repo_slug}")
    url = f"https://codeload.github.com/{repo_slug}/zip/HEAD"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HuesV2DatasetBuilder/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_zip = resp.read()

    chunks: list[CorpusChunk] = []
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        for info in zf.infolist():
            if info.is_dir() or info.file_size <= 0 or info.file_size > 256_000:
                continue
            parts = info.filename.split("/", 1)
            rel = parts[1] if len(parts) > 1 else info.filename
            if any(seg in {"target", ".git", "node_modules"} for seg in rel.split("/")):
                continue
            if not (rel.endswith(".rs") or rel.endswith(".md")):
                continue
            content = zf.read(info).decode("utf-8", errors="ignore")
            if not content.strip():
                continue
            if rel.endswith(".rs"):
                if is_hex_table_noisy(content):
                    continue
                chunks.extend(chunk_rust(f"{repo_slug}/{rel}", content, max_chars=max_chars))
            else:
                chunks.extend(chunk_markdown(f"{repo_slug}/{rel}", content, max_chars=max_chars))
            if len(chunks) >= max_chunks:
                break
    return chunks[:max_chunks]


def _load_local_corpus_file(
    path: Path,
    default_kind: str,
    max_chars: int = 1400,
    dedup_lines: bool = True,
) -> list[CorpusChunk]:
    chunks: list[CorpusChunk] = []
    if path.is_dir():
        for fp in sorted(path.rglob("*")):
            if not fp.is_file():
                continue
            if any(seg in {".git", "target", "node_modules", "__pycache__"} for seg in fp.parts):
                continue
            if fp.suffix in {".rs", ".md", ".txt", ".jsonl"}:
                chunks.extend(
                    _load_local_corpus_file(
                        fp, default_kind=default_kind, max_chars=max_chars, dedup_lines=dedup_lines
                    )
                )
        return chunks

    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                    txt = str(obj.get("text", "")).strip()
                    rel = str(obj.get("rel_path", f"{path.name}:{idx}"))
                    kind = str(obj.get("kind", default_kind))
                except json.JSONDecodeError:
                    txt = raw
                    rel = f"{path.name}:{idx}"
                    kind = default_kind
                if len(txt) >= 20:
                    chunks.append(CorpusChunk(rel_path=rel, kind=kind, text=txt))
        return chunks

    content = path.read_text(encoding="utf-8", errors="ignore")
    if not content.strip():
        return []
    if path.suffix == ".rs":
        if is_hex_table_noisy(content):
            return []
        return chunk_rust(path.as_posix(), content, max_chars=max_chars)
    if path.suffix == ".md":
        return chunk_markdown(path.as_posix(), content, max_chars=max_chars)

    if dedup_lines:
        content = dedup_repeated_lines(content, max_line_repeats=1)

    # Plain text: split by paragraphs up to max_chars
    buf = ""
    for para in re.split(r"\n\s*\n", content):
        p = para.strip()
        if not p:
            continue
        if len(p) > max_chars:
            if buf:
                chunks.append(CorpusChunk(rel_path=path.name, kind=default_kind, text=buf))
                buf = ""
            for s in range(0, len(p), max_chars):
                part = p[s : s + max_chars].strip()
                if len(part) >= 20:
                    chunks.append(CorpusChunk(rel_path=path.name, kind=default_kind, text=part))
        elif len(buf) + len(p) + 2 <= max_chars:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            chunks.append(CorpusChunk(rel_path=path.name, kind=default_kind, text=buf))
            buf = p
    if buf and len(buf) >= 20:
        chunks.append(CorpusChunk(rel_path=path.name, kind=default_kind, text=buf))
    return chunks


def build_balanced_dataset(
    out_path: str | Path,
    ru_paths: list[str | Path] | None = None,
    rust_paths: list[str | Path] | None = None,
    huesos_path: str | Path | None = None,
    with_builtin: bool = True,
    download_ru: int = 0,
    download_rust_repos: list[str] | None = None,
    hf_ru_repo: str | None = None,
    hf_ru_count: int = 0,
    hf_chat_repo: str | None = None,
    hf_chat_count: int = 0,
    hf_rust_repo: str | None = None,
    hf_rust_count: int = 0,
    rust_repo_max_chunks: int = 2000,
    dedup_lines: bool = True,
    ru_ratio: float = 0.50,
    max_total_chunks: int = 8000,
    max_upsample: int = 8,
    seed: int = 42,
) -> dict:
    """
    Build a clean, deduplicated, leakage-free JSONL dataset balanced between
    Russian literacy/dialogue and Rust coding.
    """
    ru_pool: list[CorpusChunk] = []
    rust_pool: list[CorpusChunk] = []

    if with_builtin:
        for item in BUILTIN_RU_DOCS:
            ru_pool.append(
                CorpusChunk(rel_path=item["rel_path"], kind="ru", text=item["text"])
            )
        for item in BUILTIN_RUST_DOCS:
            rust_pool.append(
                CorpusChunk(rel_path=item["rel_path"], kind="rust", text=item["text"])
            )

    for rp in ru_paths or []:
        for ch in _load_local_corpus_file(Path(rp), default_kind="ru", dedup_lines=dedup_lines):
            if _is_russian_dominant(ch.text, ch.rel_path, ch.kind):
                ru_pool.append(ch)
            else:
                rust_pool.append(ch)

    for cp in rust_paths or []:
        for ch in _load_local_corpus_file(Path(cp), default_kind="rust", dedup_lines=dedup_lines):
            if _is_russian_dominant(ch.text, ch.rel_path, ch.kind):
                ru_pool.append(ch)
            else:
                rust_pool.append(ch)

    if huesos_path is not None:
        h_chunks = collect_huesos_corpus(huesos_path)
        h_qa = build_huesos_qa_chunks(h_chunks)
        for ch in h_chunks + h_qa:
            if _is_russian_dominant(ch.text, ch.rel_path, ch.kind):
                ru_pool.append(ch)
            else:
                rust_pool.append(ch)

    if download_ru > 0:
        try:
            ru_pool.extend(fetch_wikipedia_ru(target_chunks=download_ru))
        except Exception as exc:
            print(f"[warn] Failed downloading Russian Wikipedia: {exc}", flush=True)

    if hf_ru_count > 0 and hf_ru_repo:
        try:
            ru_pool.extend(fetch_hf_corpus(hf_ru_repo, kind="ru", target_chunks=hf_ru_count))
        except Exception as exc:
            print(f"[warn] Failed streaming HF RU corpus ({hf_ru_repo}): {exc}", flush=True)

    if hf_chat_count > 0 and hf_chat_repo:
        try:
            for ch in fetch_hf_corpus(hf_chat_repo, kind="chat", target_chunks=hf_chat_count):
                if _is_russian_dominant(ch.text, ch.rel_path, ch.kind):
                    ru_pool.append(ch)
                else:
                    rust_pool.append(ch)
        except Exception as exc:
            print(f"[warn] Failed streaming HF Chat corpus ({hf_chat_repo}): {exc}", flush=True)

    if hf_rust_count > 0 and hf_rust_repo:
        try:
            rust_pool.extend(fetch_hf_corpus(hf_rust_repo, kind="rust", target_chunks=hf_rust_count))
        except Exception as exc:
            print(f"[warn] Failed streaming HF Rust corpus ({hf_rust_repo}): {exc}", flush=True)

    for repo in download_rust_repos or []:
        try:
            rust_pool.extend(fetch_rust_github_repo(repo_slug=repo, max_chunks=rust_repo_max_chunks))
        except Exception as exc:
            print(f"[warn] Failed downloading Rust repo {repo}: {exc}", flush=True)

    # Deduplicate and strictly strip any benchmark eval leakage (including substring matches)
    forbidden = [f for f in get_benchmark_forbidden_texts() if len(f) >= 24]
    seen_hashes: set[str] = set()
    dropped_dups = 0
    dropped_leaks = 0

    def _clean_pool(pool: list[CorpusChunk]) -> list[CorpusChunk]:
        nonlocal dropped_dups, dropped_leaks
        out: list[CorpusChunk] = []
        for ch in pool:
            norm = " ".join(ch.text.split()).lower()
            if not norm:
                continue
            if any(f in norm for f in forbidden):
                dropped_leaks += 1
                continue
            h = hashlib.sha1(norm.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                dropped_dups += 1
                continue
            seen_hashes.add(h)
            out.append(ch)
        return out

    ru_clean = _clean_pool(ru_pool)
    rust_clean = _clean_pool(rust_pool)

    rng = random.Random(seed)
    rng.shuffle(ru_clean)
    rng.shuffle(rust_clean)

    # Rebalance domains toward ru_ratio by character volume without excessive repetition
    ru_ratio = min(0.95, max(0.05, float(ru_ratio)))
    if ru_clean and rust_clean:
        avg_ru_chars = sum(len(c.text) for c in ru_clean) / len(ru_clean)
        avg_rust_chars = sum(len(c.text) for c in rust_clean) / len(rust_clean)

        # Solve for N_ru and N_rust such that:
        # (N_ru * avg_ru_chars) / (N_ru * avg_ru_chars + N_rust * avg_rust_chars) ≈ ru_ratio
        # Start with total chunks bounded by max_total_chunks and max_upsample.
        max_ru_n = min(max_total_chunks, len(ru_clean) * max_upsample)
        max_rust_n = min(max_total_chunks, len(rust_clean) * max_upsample)

        # Base total character budget using the natural union capped at max_total_chunks
        natural_chars = sum(len(c.text) for c in ru_clean) + sum(len(c.text) for c in rust_clean)
        # Cap total chunks <= max_total_chunks
        est_chunks_per_char = (
            ru_ratio / max(1.0, avg_ru_chars)
            + (1.0 - ru_ratio) / max(1.0, avg_rust_chars)
        )
        max_chars_for_chunk_cap = max_total_chunks / max(1e-9, est_chunks_per_char)
        max_chars_for_ru_up = (max_ru_n * avg_ru_chars) / ru_ratio
        max_chars_for_rust_up = (max_rust_n * avg_rust_chars) / (1.0 - ru_ratio)

        # Allow upsampling smaller pool cleanly when natural volume is imbalanced
        desired_chars = min(
            max(natural_chars, min(max_chars_for_ru_up, max_chars_for_rust_up)),
            max_chars_for_chunk_cap,
            max_chars_for_ru_up,
            max_chars_for_rust_up,
        )
        target_ru = max(1, min(max_ru_n, int(round((desired_chars * ru_ratio) / max(1.0, avg_ru_chars)))))
        target_rust = max(1, min(max_rust_n, int(round((desired_chars * (1.0 - ru_ratio)) / max(1.0, avg_rust_chars)))))

        # Ensure combined chunks stay within max_total_chunks
        if target_ru + target_rust > max_total_chunks:
            scale = max_total_chunks / float(target_ru + target_rust)
            target_ru = max(1, int(target_ru * scale))
            target_rust = max(1, max_total_chunks - target_ru)

        def _sample_to(pool: list[CorpusChunk], target_n: int) -> list[CorpusChunk]:
            if target_n <= len(pool):
                return pool[:target_n]
            res = list(pool)
            while len(res) < target_n:
                extra = list(pool)
                rng.shuffle(extra)
                res.extend(extra[: target_n - len(res)])
            return res

        ru_final = _sample_to(ru_clean, target_ru)
        rust_final = _sample_to(rust_clean, target_rust)
    else:
        ru_final = ru_clean[:max_total_chunks]
        rust_final = rust_clean[:max_total_chunks]

    merged = ru_final + rust_final
    rng.shuffle(merged)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ch in merged:
            f.write(
                json.dumps(
                    {"rel_path": ch.rel_path, "kind": ch.kind, "text": ch.text},
                    ensure_ascii=False,
                )
                + "\n"
            )

    ru_chars = sum(len(c.text) for c in ru_final)
    rust_chars = sum(len(c.text) for c in rust_final)
    tot_chars = max(1, ru_chars + rust_chars)

    return {
        "out_path": str(out),
        "total_chunks": len(merged),
        "ru_chunks": len(ru_final),
        "rust_chunks": len(rust_final),
        "unique_ru": len(ru_clean),
        "unique_rust": len(rust_clean),
        "ru_chars_pct": 100.0 * ru_chars / tot_chars,
        "rust_chars_pct": 100.0 * rust_chars / tot_chars,
        "dropped_duplicates": dropped_dups,
        "dropped_benchmark_leaks": dropped_leaks,
    }
