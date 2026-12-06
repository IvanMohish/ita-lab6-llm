# Будує workflow n8n для ЛР6: Form → Prompt → Groq → Validation → IF → Google Sheets / Telegram (HITL)
import json, uuid, sys

SYSTEM_PROMPT = open("n8n/system_prompt.txt", encoding="utf-8").read()
MODEL = "qwen/qwen3.8-27b"
SHEET_ID = sys.argv[1] if len(sys.argv) > 1 else "SHEET_ID"
CHAT_ID = "-1006030255771"                      # канал з ЛР2

prompt_js = r"""// Формування тіла запиту до Groq (ті самі промпт і параметри, що в Colab)
const SYSTEM_PROMPT = %s;
const ocr = ($json['OCR-текст накладної'] || '').trim();
const bert = ($json['Сутності BERT (JSON, необов\'язково)'] || '').trim();
let user = '=== ДЖЕРЕЛО 1: Сирий текст з Лабораторної № 4 (OCR) ===\n' + ocr;
if (bert) user += '\n\n=== ДЖЕРЕЛО 2: Сутності BERT з Лабораторної № 5 ===\n' + bert;
return [{ json: {
  ocr_text: ocr,
  body: {
    model: %s,
    temperature: 0,
    max_tokens: 1000,
    reasoning_effort: 'none',
    response_format: { type: 'json_object' },
    messages: [ { role: 'system', content: SYSTEM_PROMPT }, { role: 'user', content: user } ],
  },
} }];""" % (json.dumps(SYSTEM_PROMPT, ensure_ascii=False), json.dumps(MODEL))

validate_js = r"""// Парсинг відповіді LLM та детермінована бізнес-валідація (як validate() у Colab)
const resp = $input.first().json;
const content = (resp.choices?.[0]?.message?.content || '').replace(/<think>[\s\S]*?<\/think>/g, '').trim();
let d = {}; const problems = []; const warnings = [];   // problems блокують запис, warnings лише позначаються
if (resp.error) problems.push('помилка LLM API: ' + (resp.error.message || JSON.stringify(resp.error)).slice(0, 300));
try { d = JSON.parse(content); } catch (e) { problems.push('відповідь не є JSON: ' + e.message); }
const items = Array.isArray(d.items) ? d.items : [];
const calc_sum = Math.round(items.reduce((s, it) => s + (typeof it.total === 'number' ? it.total : 0), 0) * 100) / 100;
const doc_total = typeof d.total_amount === 'number' ? d.total_amount : 0;
const discrepancy = Math.round(Math.abs(calc_sum - doc_total) * 100) / 100;
if (doc_total <= 0) problems.push('немає суми до сплати');
if (discrepancy > 0.05) problems.push(`сума позицій ${calc_sum} ≠ TOTAL ${doc_total}`);
if (!d.carrier_name) problems.push('немає перевізника');
if (!/^\d{4}-\d{2}-\d{2}$/.test(d.date || '')) problems.push('дата не у форматі YYYY-MM-DD');
if (!/^\d{14}$/.test(d.waybill_number || '')) warnings.push('номер накладної не відновлено (не 14 цифр)');
const vat = d.vat_rate && doc_total ? Math.round(doc_total * d.vat_rate / (100 + d.vat_rate) * 100) / 100 : null;
return [{ json: {
  is_valid: problems.length === 0,
  problems: problems.join('; '),
  warnings: warnings.join('; '),
  calc_sum, doc_total, discrepancy, vat_included: vat,
  model: resp.model, usage_tokens: resp.usage?.total_tokens ?? null,
  reasoning: d.reasoning || '',
  carrier_name: d.carrier_name ?? null, edrpou: d.edrpou ?? null, waybill_number: d.waybill_number ?? null,
  date: d.date ?? null, sender_name: d.sender_name ?? null, sender_city: d.sender_city ?? null,
  recipient_name: d.recipient_name ?? null, recipient_city: d.recipient_city ?? null,
  weight_kg: d.weight_kg ?? null, places: d.places ?? null, declared_value: d.declared_value ?? null,
  vat_rate: d.vat_rate ?? null, payment_method: d.payment_method ?? null,
  items: JSON.stringify(items),
} }];"""

nid = lambda: str(uuid.uuid4())
cols = {
    "Оброблено": "={{ $now.setZone('Europe/Kyiv').toFormat('dd.MM.yyyy HH:mm:ss') }}",
    "Номер накладної": "={{ $json.waybill_number }}", "Дата": "={{ $json.date }}",
    "Перевізник": "={{ $json.carrier_name }}", "Відправник": "={{ $json.sender_name }}",
    "Місто відправника": "={{ $json.sender_city }}", "Одержувач": "={{ $json.recipient_name }}",
    "Місто одержувача": "={{ $json.recipient_city }}", "Вага, кг": "={{ $json.weight_kg }}",
    "Оголошена цінність": "={{ $json.declared_value }}", "До сплати": "={{ $json.doc_total }}",
    "ПДВ у сумі": "={{ $json.vat_included }}", "Модель": "={{ $json.model }}", "Попередження": "={{ $json.warnings }}",
}
nodes = [
    {"id": nid(), "name": "Form Trigger", "type": "n8n-nodes-base.formTrigger", "typeVersion": 2.2, "position": [0, 0],
     "webhookId": nid(),
     "parameters": {"formTitle": "ЛР6: OCR-текст накладної → LLM",
                    "formDescription": "Вставте сирий текст накладної після OCR (ЛР4). Сутності BERT (ЛР5) — необов'язково.",
                    "formFields": {"values": [
                        {"fieldLabel": "OCR-текст накладної", "fieldType": "textarea", "requiredField": True},
                        {"fieldLabel": "Сутності BERT (JSON, необов'язково)", "fieldType": "textarea"}]},
                    "options": {}}},
    {"id": nid(), "name": "Побудова промпту", "type": "n8n-nodes-base.code", "typeVersion": 2, "position": [220, 0],
     "parameters": {"jsCode": prompt_js}},
    {"id": nid(), "name": "HTTP: Groq LLM", "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2, "position": [440, 0],
     "parameters": {"method": "POST", "url": "https://api.groq.com/openai/v1/chat/completions",
                    "authentication": "genericCredentialType", "genericAuthType": "httpHeaderAuth",
                    "sendBody": True, "specifyBody": "json", "jsonBody": "={{ JSON.stringify($json.body) }}",
                    "options": {"timeout": 120000}},
     # повтор при збої (Groq іноді повертає json_validate_failed) і вихід помилки -> валідація -> HITL
     "retryOnFail": True, "maxTries": 3, "waitBetweenTries": 5000, "onError": "continueErrorOutput"},
    {"id": nid(), "name": "Code: валідація", "type": "n8n-nodes-base.code", "typeVersion": 2, "position": [660, 0],
     "parameters": {"jsCode": validate_js}},
    {"id": nid(), "name": "IF: is_valid", "type": "n8n-nodes-base.if", "typeVersion": 2.2, "position": [880, 0],
     "parameters": {"conditions": {"options": {"caseSensitive": True, "leftValue": "", "typeValidation": "strict", "version": 2},
                                   "conditions": [{"id": nid(), "leftValue": "={{ $json.is_valid }}", "rightValue": "",
                                                   "operator": {"type": "boolean", "operation": "true", "singleValue": True}}],
                                   "combinator": "and"}, "options": {}}},
    {"id": nid(), "name": "Google Sheets: валідні", "type": "n8n-nodes-base.googleSheets", "typeVersion": 4.5, "position": [1100, -100],
     "parameters": {"operation": "append",
                    "documentId": {"__rl": True, "value": SHEET_ID, "mode": "id"},
                    "sheetName": {"__rl": True, "value": "gid=0", "mode": "list", "cachedResultName": "Аркуш1"},
                    "columns": {"mappingMode": "defineBelow", "value": cols, "matchingColumns": [],
                                "schema": [{"id": k, "displayName": k, "required": False, "defaultMatch": False, "display": True,
                                            "type": "string", "canBeUsedToMatch": True} for k in cols]},
                    "options": {}},
     "credentials": {"googleSheetsOAuth2Api": {"id": "E0ljppE5v5J7oqs8", "name": "Google Sheets account"}}},
    {"id": nid(), "name": "Telegram: бухгалтеру (HITL)", "type": "n8n-nodes-base.telegram", "typeVersion": 1.2, "position": [1100, 120],
     "parameters": {"chatId": CHAT_ID,
                    "text": "=⚠️ Накладна потребує ручної перевірки (Human-in-the-Loop)\n"
                            "Причини: {{ $json.problems }}\n"
                            "Попередження: {{ $json.warnings }}\n"
                            "Сума позицій: {{ $json.calc_sum }} | До сплати: {{ $json.doc_total }} | Розбіжність: {{ $json.discrepancy }}\n"
                            "Номер: {{ $json.waybill_number }} | Дата: {{ $json.date }}\n"
                            "Відправник: {{ $json.sender_name }} ({{ $json.sender_city }}) → Одержувач: {{ $json.recipient_name }} ({{ $json.recipient_city }})\n\n"
                            "🧠 reasoning:\n{{ $json.reasoning.slice(0, 2500) }}",
                    "additionalFields": {"appendAttribution": False}},
     "credentials": {"telegramApi": {"id": "j9BRNDAB0bgQUFWz", "name": "Telegram account"}}},
]
names = [n["name"] for n in nodes]
conn = lambda a, b, idx=0: None
connections = {
    "Form Trigger": {"main": [[{"node": "Побудова промпту", "type": "main", "index": 0}]]},
    "Побудова промпту": {"main": [[{"node": "HTTP: Groq LLM", "type": "main", "index": 0}]]},
    "HTTP: Groq LLM": {"main": [[{"node": "Code: валідація", "type": "main", "index": 0}],
                                 [{"node": "Code: валідація", "type": "main", "index": 0}]]},
    "Code: валідація": {"main": [[{"node": "IF: is_valid", "type": "main", "index": 0}]]},
    "IF: is_valid": {"main": [[{"node": "Google Sheets: валідні", "type": "main", "index": 0}],
                               [{"node": "Telegram: бухгалтеру (HITL)", "type": "main", "index": 0}]]},
}
wf = {"name": "ЛР6: LLM-екстракція накладної (Groq + HITL)", "nodes": nodes, "connections": connections,
      "settings": {"executionOrder": "v1"}, "pinData": {}}
json.dump(wf, open("n8n/Lab6_LLM_Waybill.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("nodes:", names, "| size:", len(json.dumps(wf, ensure_ascii=False)))
