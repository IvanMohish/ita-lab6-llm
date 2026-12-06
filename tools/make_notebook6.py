# Генератор блокнота ЛР6: Lab6_LLM_Mohish.ipynb (Groq LLM + Pydantic + валідація)
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# ЛР6. Генеративний ШІ в автоматизації (LLM + Structured Outputs)

**Дисципліна:** Інтелектуальні технології автоматизації  **Виконав:** Могіш Іван Васильович, група ІСТ-41

**Документ:** експрес-накладна «Нова Пошта» (ЛР4) — замість касового чека, тому схема Pydantic описує поля накладної.

**Вхідні дані:**
* `ocr_result_noisy.txt` — OCR фото після пікселізації N = 3 (реалістичний шум: «ДАТН», «РОЗРАЖУНОК», розірваний номер);
* `ocr_result_noisy_N5.txt` — OCR при N = 5 (межа відмовостійкості з ЛР4, майже суцільне «сміття»);
* `ner_extracted.json` — сутності моделі Babelscape/wikineural-multilingual-ner з ЛР5.""")

md("## Крок 1. Підготовка середовища та Pydantic-схеми")
code("""!pip install -q openai pydantic pandas""")
code("""from pydantic import BaseModel, Field
from typing import List, Optional

class WaybillItem(BaseModel):
    name: str = Field(description="Послуга або вантаж (напр., 'Доставка', 'Документи')")
    quantity: float = Field(description="Кількість одиниць / місць", default=1.0)
    price: Optional[float] = Field(description="Ціна за одиницю, грн", default=None)
    total: Optional[float] = Field(description="Вартість позиції, грн", default=None)

class ExtractedWaybill(BaseModel):
    reasoning: str = Field(description=(
        "Chain-of-Thought: 1) виправлення помилок OCR (схожі літери, латиниця/кирилиця, розірвані числа); "
        "2) звірка з сутностями BERT (ЛР5); 3) визначення ролей (відправник/одержувач); "
        "4) арифметична перевірка: сума позицій = сумі до сплати, ПДВ входить у суму."))
    carrier_name: Optional[str] = Field(description="Перевізник (назва юрособи)", default=None)
    edrpou: Optional[str] = Field(description="Код ЄДРПОУ перевізника (8 цифр)", default=None)
    waybill_number: Optional[str] = Field(description="Номер експрес-накладної (14 цифр, без пробілів)", default=None)
    date: Optional[str] = Field(description="Дата оформлення у форматі YYYY-MM-DD", default=None)
    sender_name: Optional[str] = Field(description="ПІБ відправника", default=None)
    sender_city: Optional[str] = Field(description="Місто відправника", default=None)
    recipient_name: Optional[str] = Field(description="ПІБ одержувача", default=None)
    recipient_city: Optional[str] = Field(description="Місто одержувача", default=None)
    weight_kg: Optional[float] = Field(description="Вага, кг", default=None)
    places: Optional[int] = Field(description="Кількість місць", default=None)
    declared_value: Optional[float] = Field(description="Оголошена цінність, грн", default=None)
    items: List[WaybillItem] = Field(description="Платні позиції (послуги), які входять у суму до сплати", default_factory=list)
    vat_rate: Optional[float] = Field(description="Ставка ПДВ, %", default=None)
    total_amount: Optional[float] = Field(description="Сума до сплати, грн (TOTAL)", default=None)
    payment_method: Optional[str] = Field(description="Спосіб оплати (готівка / безготівковий)", default=None)

print("[+] Схему ExtractedWaybill скомпільовано. Полів:", len(ExtractedWaybill.model_fields))""")

md("""## Крок 2. Ініціалізація клієнта Groq та завантаження вхідних даних
Ключ API зберігається в **Colab Secrets** під назвою `groq-api-key` (у коді його немає).""")
code("""import os, json, re, time, urllib.request
import pandas as pd
from google.colab import userdata
from openai import OpenAI

raw_key = userdata.get('groq-api-key')
if not raw_key:
    raise ValueError("Секрет 'groq-api-key' не знайдено!")
client_groq = OpenAI(api_key=raw_key.strip(), base_url="https://api.groq.com/openai/v1")

# Вибір моделі: перша доступна з переліку (модель із методички — перша)
available = sorted(m.id for m in client_groq.models.list().data)
PREFERRED = ["qwen/qwen3.8-27b", "qwen/qwen3-32b", "llama-3.3-70b-versatile",
             "openai/gpt-oss-120b", "meta-llama/llama-4-maverick-17b-128e-instruct"]
MODEL = next(m for m in PREFERRED if m in available)
print("Доступні моделі Groq:", available)
print("[+] Обрана модель:", MODEL)

REPO_RAW = "https://raw.githubusercontent.com/IvanMohish/ita-lab6-llm/main/data/"
for fn in ["ocr_result_noisy.txt", "ocr_result_noisy_N5.txt", "ner_extracted.json"]:
    if not os.path.exists(fn):
        urllib.request.urlretrieve(REPO_RAW + fn, fn)

with open('ocr_result_noisy.txt', 'r', encoding='utf-8') as f:
    raw_ocr_text = f.read().strip()
with open('ocr_result_noisy_N5.txt', 'r', encoding='utf-8') as f:
    raw_ocr_text_n5 = f.read().strip()
print("[+] Артефакт Лаб. 4 (ocr_result_noisy.txt, N = 3):", len(raw_ocr_text.splitlines()), "рядків")
print("[+] Артефакт Лаб. 4 (ocr_result_noisy_N5.txt, N = 5):", len(raw_ocr_text_n5.splitlines()), "рядків")
with open('ner_extracted.json', 'r', encoding='utf-8') as f:
    bert_entities = json.load(f)
print("[+] Артефакт Лаб. 5 (ner_extracted.json) завантажено.")

print("\\n--- Фрагмент зашумленого тексту (N = 3) ---")
print(raw_ocr_text.replace("\\n", " | ")[:700])
print("\\n--- Сутності, розпізнані моделлю BERT у Лабораторній № 5 ---")
print(json.dumps(bert_entities, ensure_ascii=False, indent=2))""")

md("""## Крок 3. Експеримент із Temperature
Спочатку — запит із максимальною варіативністю (T = 1.0), без схеми й без обмеження формату. Запит повторюється 3 рази,
щоб побачити нестабільність. Потім той самий «наївний» промпт при T = 0.0 (2 рази).""")
code("""def ask(messages, temperature, json_mode=False):
    \"\"\"Виклик Groq; для моделей Qwen3 вимикаємо «думання» вголос, щоб у відповіді був лише результат.\"\"\"
    # max_tokens=1000: безкоштовний тариф Groq для цієї моделі обмежує вихід 1000 токенів/хв (OTPM)
    kw = dict(model=MODEL, temperature=temperature, messages=messages, max_tokens=1000)
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    if MODEL.startswith("qwen/qwen3"):
        kw["reasoning_effort"] = "none"
    for attempt in range(6):
        try:
            r = client_groq.chat.completions.create(**kw)
            break
        except Exception as e:
            if "reasoning" in str(e) and "reasoning_effort" in kw:   # модель не підтримує reasoning_effort
                kw.pop("reasoning_effort"); continue
            if "rate_limit" in str(e) and attempt < 5:               # ліміт токенів за хвилину — чекаємо
                print(f"   [rate limit] очікування 30 с (спроба {attempt + 1})"); time.sleep(30); continue
            raise
    return re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()

def try_json(s):
    try:
        json.loads(s); return "валідний JSON"
    except Exception as e:
        return f"НЕ JSON ({type(e).__name__})"

naive = [{"role": "system", "content": "Витягни дані з цієї накладної у JSON."},
         {"role": "user", "content": raw_ocr_text}]
chaos = []
for run in range(1, 4):
    out = ask(naive, temperature=1.0)
    chaos.append(out)
    print(f"\\n========== T = 1.0, запуск {run}: {len(out)} символів, {try_json(out)} ==========")
    print(out[:1500])
greedy = [ask(naive, temperature=0.0) for _ in range(2)]
print("\\n========== T = 0.0 (наївний промпт), 2 запуски ==========")
print(greedy[0][:1500])
print("\\nВідповіді при T = 1.0 однакові між собою:", len(set(chaos)) == 1, "| різних варіантів:", len(set(chaos)))
print("Відповіді при T = 0.0 однакові між собою:", greedy[0] == greedy[1])""")

md("""## Крок 4. Детермінована екстракція: System Prompt + Few-Shot + Chain-of-Thought + T = 0 + json_object
Сирий OCR-текст (ЛР4) — основне джерело, сутності BERT (ЛР5) — додатковий орієнтир. Результат перевіряється Pydantic.""")
code("""schema = ExtractedWaybill.model_json_schema()

system_prompt = (
    "Ти — експертний автономний модуль інтелектуального вилучення даних з логістичних документів. "
    "Тобі надано: 1) сирий текст експрес-накладної після OCR (Лаб. 4) — у ньому є помилки: схожі літери "
    "(А↔Н, Х↔Ж, И↔М), латиниця замість кирилиці, розірвані числа, переставлені рядки; "
    "2) попередньо розпізнані моделлю BERT сутності (Лаб. 5) з класами PER/LOC/ORG і впевненістю. "
    "Твоє завдання — зіставити ці джерела, виправити шуми розпізнавання, визначити ролі (відправник, одержувач) "
    "та повернути СТРОГО валідний JSON за наданою схемою.\\n"
    f"Контракт схеми: {json.dumps(schema, ensure_ascii=False)}\\n"
    "ВИМОГИ:\\n"
    "- Поверни ТІЛЬКИ чистий JSON-об'єкт без маркдаун-тегів.\\n"
    "- Спочатку заповни поле reasoning: опиши виправлення OCR, звірку з BERT і арифметичну перевірку суми.\\n"
    "- Не вигадуй значень: якщо поле неможливо надійно відновити з тексту — став null.\\n"
    "- Номер накладної — рівно 14 цифр без пробілів (у тексті його частини можуть стояти в різних рядках).\\n"
    "- Використовуй точні імена ключів зі схеми."
)
few_shot_example = (
    "\\n\\nПРИКЛАД ОБРОБКИ (умовні дані, не з цього документа):\\n"
    "Текст: 'ТОВ ЕКСПРЕС-ЛОГІСТИК | ЄДРПОУ 12345678 | ЕКСПРЕС-НАКЛАДНА № | 5900 1234 567890 | ДАТН ОФОРМЛЕННЯ ПТ 05.03.2026 | "
    "ВІДПРАВНИК | ПЕТРЕНКО ОЛЕГ | М.ЛЬВІВ | ОДЕРЧУВАЧ | ІВАНЕНКО ОЛЬГА | М.КИЇВ | ВАГА: 2 КГ | МІCЦb: 1 | "
    "ОГОЛОШЕНА ЦІННІСТЬ: 500 ГРН | ДОСТАВКУ СПЛАЧУЄ ВІДПРАВНИК: 120 ГРН, В ТОМУ ЧИСЛІ ПДВ 20% | БЕЗГОТІВКОВИЙ РОЗРАЖУНОК'\\n"
    "Відповідь: {\\n"
    ' "reasoning": "ДАТН→ДАТА, ОДЕРЧУВАЧ→ОДЕРЖУВАЧ, РОЗРАЖУНОК→РОЗРАХУНОК, МІCЦb→МІСЦЬ; номер 5900+1234+567890 = 59001234567890 (14 цифр); '
    'дата 05.03.2026 → 2026-03-05; платна позиція одна — доставка 120 грн; сума позицій 120 = до сплати 120; ПДВ 20% входить у суму (20 грн).",\\n'
    ' "carrier_name": "ТОВ «Експрес-Логістик»", "edrpou": "12345678", "waybill_number": "59001234567890", "date": "2026-03-05",\\n'
    ' "sender_name": "Петренко Олег", "sender_city": "Львів", "recipient_name": "Іваненко Ольга", "recipient_city": "Київ",\\n'
    ' "weight_kg": 2.0, "places": 1, "declared_value": 500.0,\\n'
    ' "items": [{"name": "Доставка", "quantity": 1.0, "price": 120.0, "total": 120.0}],\\n'
    ' "vat_rate": 20.0, "total_amount": 120.0, "payment_method": "безготівковий"\\n'
    "}"
)
system_prompt = system_prompt + few_shot_example

def extract(ocr_text):
    raw_json = ask([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            f"=== ДЖЕРЕЛО 1: Сирий текст з Лабораторної № 4 (OCR) ===\\n{ocr_text}\\n\\n"
            f"=== ДЖЕРЕЛО 2: Сутності BERT з Лабораторної № 5 ===\\n{json.dumps(bert_entities, ensure_ascii=False)}")},
    ], temperature=0.0, json_mode=True)
    return raw_json, ExtractedWaybill.model_validate_json(raw_json)    # валідація контракту Pydantic

def show(d, title):
    print(f"=================== {title}: ХІД ДУМОК МОДЕЛІ (Chain-of-Thought) ===================")
    print(d.reasoning)
    print("=" * 80)
    for k, v in d.model_dump(exclude={"reasoning", "items"}).items():
        print(f"{k:<16}: {v}")
    print("Позиції:")
    for it in d.items:
        print(f"  - {it.name:<25} | К-сть: {it.quantity:<4} | Ціна: {it.price} | Разом: {it.total}")

raw_n3, llm_data = extract(raw_ocr_text)
raw_n3_again, llm_data_again = extract(raw_ocr_text)
show(llm_data, "N = 3")
print("\\nПовторний запуск при T = 0.0 дав ідентичний JSON:", raw_n3 == raw_n3_again)""")
code("""raw_n5, llm_data_n5 = extract(raw_ocr_text_n5)
show(llm_data_n5, "N = 5")""")
code("""# Поле reasoning (Chain-of-Thought) з перенесенням рядків — для зручного читання
import textwrap
for title, d in [("N = 3", llm_data), ("N = 5", llm_data_n5)]:
    print(f"===== reasoning, {title} =====")
    print(textwrap.fill(d.reasoning, width=60), "\\n")""")

md("""## Крок 5. Порівняння BERT (Лаб. 5) та LLM (Лаб. 6)
Еталон (ground truth) складено вручну з оригінального фото накладної (телефони не включено).
Текстові поля порівнюються після нормалізації (регістр, лапки, пробіли), числові — точно.
Оцінка: 1 — повний збіг, 0.5 — частковий (подібність ≥ 0.8 або еталон міститься у відповіді), 0 — немає/помилка.""")
code("""import difflib
TRUTH = {
    "carrier_name": "ТОВ «Нова Пошта»", "edrpou": "31316718", "waybill_number": "20451491634136",
    "date": "2026-07-20", "sender_name": "Кушнірчук Анастасія Вадимівна", "sender_city": "Івано-Франківськ",
    "recipient_name": "Ковтун Людмила", "recipient_city": "Бучач", "weight_kg": 0.5, "places": 1,
    "declared_value": 200.0, "vat_rate": 20.0, "total_amount": 90.0, "payment_method": "готівка",
}
norm = lambda s: re.sub(r"[^\\w]", "", str(s).casefold().replace("м.", "").replace("тов", ""))

def score(pred, truth):
    if pred is None or pred == "":
        return 0.0
    if isinstance(truth, (int, float)):
        try:
            return 1.0 if abs(float(pred) - float(truth)) < 1e-6 else 0.0
        except Exception:
            return 0.0
    a, b = norm(pred), norm(truth)
    if a == b:
        return 1.0
    if truth == "готівка" and a.startswith("готівк"):
        return 1.0
    return 0.5 if (b in a or a in b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8) else 0.0

# Відповідник полів у сутностях BERT (у BERT немає ролей, дат і чисел — лише PER/LOC/ORG)
ents = bert_entities["entities"]
def bert_field(field):
    per = [e["word"] for e in ents if e["entity_group"] == "PER"]
    loc = [e["word"].replace(" - ", "-") for e in ents if e["entity_group"] == "LOC"]
    org = [e["word"] for e in ents if e["entity_group"] == "ORG"]
    return {"carrier_name": org[0] if org else None,
            "sender_name": per[0] if per else None,          # BERT не знає ролі — беремо першу PER
            "sender_city": loc[0] if loc else None,
            "recipient_name": per[1] if len(per) > 1 else None,
            "recipient_city": loc[1] if len(loc) > 1 else None}.get(field)

rows = []
for f, truth in TRUTH.items():
    b, l3, l5 = bert_field(f), getattr(llm_data, f), getattr(llm_data_n5, f)
    rows.append({"Поле": f, "Еталон": truth, "BERT-NER (ЛР5)": b, "оц.B": score(b, truth),
                 "LLM, N=3": l3, "оц.3": score(l3, truth), "LLM, N=5": l5, "оц.5": score(l5, truth)})
acc = pd.DataFrame(rows)
pd.set_option("display.max_colwidth", 40); pd.set_option("display.width", 250)
print(acc.to_string(index=False))
print("\\nТочність по полях (сума балів / кількість полів):")
for col, name in [("оц.B", "BERT-NER (ЛР5)"), ("оц.3", "LLM, N = 3"), ("оц.5", "LLM, N = 5")]:
    print(f"  {name:<16}: {acc[col].sum():.1f} / {len(acc)} = {100 * acc[col].mean():.1f} %")""")
code("""# Зведена матриця за зразком методички (BERT-NER vs Groq LLM)
per = [e["word"] for e in ents if e["entity_group"] == "PER"]
loc = [e["word"] for e in ents if e["entity_group"] == "LOC"]
comparison_data = [
    {"Критерій / Поле": "Назва перевізника (ORG)",
     "BERT-NER (ЛР5)": ", ".join(e["word"] for e in ents if e["entity_group"] == "ORG") or "Не знайдено",
     "LLM Groq (ЛР6, N=3)": llm_data.carrier_name or "Не знайдено",
     "Коментар": "BERT не виділив «Нова Пошта» як ORG; LLM відновлює назву за контекстом"},
    {"Критерій / Поле": "Формат дати",
     "BERT-NER (ЛР5)": "Не знайдено (дат у класах CoNLL немає)",
     "LLM Groq (ЛР6, N=3)": llm_data.date or "Не знайдено",
     "Коментар": "LLM нормалізує у ISO 8601 (YYYY-MM-DD)"},
    {"Критерій / Поле": "Особи та ролі",
     "BERT-NER (ЛР5)": "; ".join(per) + " — без ролей",
     "LLM Groq (ЛР6, N=3)": f"відправник: {llm_data.sender_name}; одержувач: {llm_data.recipient_name}",
     "Коментар": "BERT лише позначає PER; LLM визначає роль за контекстом"},
    {"Критерій / Поле": "Локації",
     "BERT-NER (ЛР5)": "; ".join(loc),
     "LLM Groq (ЛР6, N=3)": f"{llm_data.sender_city} → {llm_data.recipient_city}",
     "Коментар": "LLM пов'язує місто з відправником/одержувачем"},
    {"Критерій / Поле": "Номер накладної",
     "BERT-NER (ЛР5)": "Не знайдено",
     "LLM Groq (ЛР6, N=3)": llm_data.waybill_number or "Не знайдено",
     "Коментар": "OCR розірвав номер на частини; LLM склеює їх"},
    {"Критерій / Поле": "Позиції та сума (TOTAL)",
     "BERT-NER (ЛР5)": "Не знайдено (чисел у класах CoNLL немає)",
     "LLM Groq (ЛР6, N=3)": f"{len(llm_data.items)} поз., до сплати {llm_data.total_amount}",
     "Коментар": "LLM будує зв'язаний масив і дозволяє арифметичну перевірку"},
]
df_benchmark = pd.DataFrame(comparison_data)
pd.set_option("display.max_colwidth", None)
display(df_benchmark)""")

md("""## Крок 6. Програмна бізнес-валідація (арифметика + обов'язкові поля)
Блокуючі умови — як у методичці (сума > 0, розбіжність ≤ 0.05, є перевізник) + коректна дата; невідновлений номер накладної — попередження.
Ця сама логіка переноситься у вузол Code в n8n.""")
code("""def validate(d: ExtractedWaybill):
    calc_sum = round(sum(it.total for it in d.items if it.total is not None), 2)
    doc_total = d.total_amount or 0.0
    discrepancy = round(abs(calc_sum - doc_total), 2)
    problems, warnings = [], []              # problems блокують запис, warnings лише позначаються
    if doc_total <= 0:                       problems.append("немає суми до сплати")
    if discrepancy > 0.05:                   problems.append(f"сума позицій {calc_sum} ≠ TOTAL {doc_total}")
    if not d.carrier_name:                   problems.append("немає перевізника")
    if not d.date or not re.fullmatch(r"\\d{4}-\\d{2}-\\d{2}", d.date):
        problems.append("дата не у форматі YYYY-MM-DD")
    if not re.fullmatch(r"\\d{14}", d.waybill_number or ""):
        warnings.append("номер накладної не відновлено (не 14 цифр)")
    vat = round(doc_total * d.vat_rate / (100 + d.vat_rate), 2) if (d.vat_rate and doc_total) else None
    return {"calc_sum": calc_sum, "doc_total": doc_total, "discrepancy": discrepancy, "vat_included": vat,
            "is_valid": not problems, "problems": problems, "warnings": warnings}

for title, d in [("N = 3", llm_data), ("N = 5", llm_data_n5)]:
    v = validate(d)
    print(f"\\n[*] {title}: перевірка арифметичного балансу (Cross-Validation)")
    print(f"Розрахована сума окремих позицій: {v['calc_sum']:.2f}")
    print(f"Сума, заявлена в накладній (TOTAL): {v['doc_total']:.2f}")
    print(f"Абсолютна розбіжність: {v['discrepancy']:.2f};  ПДВ у сумі: {v['vat_included']}")
    if v["warnings"]:
        print("Попередження:", "; ".join(v["warnings"]))
    if v["is_valid"]:
        print("[✓] СТАТУС: VALIDATION PASSED. Документ консистентний -> Маршрутизація в Google Sheets.")
    else:
        print("[!] СТАТУС: VALIDATION FAILED ->", "; ".join(v["problems"]), "-> Human-in-the-Loop (Telegram).")""")

md("## Крок 7. Експорт результатів і тіла запиту для n8n")
code("""for name, raw, d in [("llm_extracted_N3.json", raw_n3, llm_data), ("llm_extracted_N5.json", raw_n5, llm_data_n5)]:
    with open(name, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "temperature": 0.0, "validation": validate(d), "data": d.model_dump()},
                  f, ensure_ascii=False, indent=2)
acc.to_csv("field_accuracy.csv", index=False)
with open("t1_outputs.json", "w", encoding="utf-8") as f:
    json.dump({"t1": chaos, "t0": greedy}, f, ensure_ascii=False, indent=2)

# Тіло HTTP-запиту, яке відправляє вузол «HTTP: Groq LLM» у n8n (ключ — у Header Auth credential, не в тілі)
n8n_body = {"model": MODEL, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": "=== ДЖЕРЕЛО 1: Сирий текст з Лабораторної № 4 (OCR) ===\\n{{ocr_text}}"}]}
if MODEL.startswith("qwen/qwen3"):
    n8n_body["reasoning_effort"] = "none"
with open("n8n_groq_body.json", "w", encoding="utf-8") as f:
    json.dump(n8n_body, f, ensure_ascii=False, indent=2)
print("[+] Збережено:", [f for f in os.listdir(".") if f.endswith((".json", ".csv")) and f != "ner_extracted.json"])
print("Модель для n8n:", MODEL, "| довжина system prompt:", len(system_prompt), "символів")""")

code("""# Вміст збережених результатів (для репозиторію та звіту)
for fn in ["llm_extracted_N3.json", "llm_extracted_N5.json"]:
    print(f"===== {fn} =====")
    print(open(fn, encoding="utf-8").read())""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, "Lab6_LLM_Mohish.ipynb")
print("cells:", len(C))
