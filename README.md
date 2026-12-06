# ЛР6. Генеративний ШІ в автоматизації (LLM + Structured Outputs)

**Дисципліна:** Інтелектуальні технології автоматизації
**Виконав:** Могіш Іван Васильович, ІСТ-41 (варіант 10)
**Перевірила:** Штаєр Лідія Омелянівна

Конвеєр: OCR-текст експрес-накладної (ЛР4) + сутності BERT (ЛР5) → Groq LLM (`qwen/qwen3.8-27b`, T = 0,
System Prompt + Few-Shot + Chain-of-Thought, `json_object`) → Pydantic → бізнес-валідація →
Google Sheets (валідні) або Telegram (Human-in-the-Loop).

## Вміст

| Шлях | Опис |
|---|---|
| `Lab6_LLM_Mohish.ipynb` | Notebook для Google Colab (ключ — у Colab Secrets `groq-api-key`) |
| `data/` | вхідні артефакти: `ocr_result_noisy.txt` (N = 3), `ocr_result_noisy_N5.txt` (N = 5), `ner_extracted.json` |
| `results/` | результати Colab: `llm_extracted_N3.json`, `llm_extracted_N5.json` |
| `n8n/Lab6_LLM_Waybill.json` | workflow n8n (Form → Prompt → HTTP Groq → Code → IF → Sheets / Telegram) |
| `n8n/build_workflow.py`, `n8n/system_prompt.txt` | генератор workflow і системний промпт |
| `n8n/executions/` | результати реальних запусків n8n (22 — N = 3 → Sheets, 23 — N = 5 → Telegram) |
| `tools/make_notebook6.py` | генератор Notebook |
| `report/` | звіт DOCX і PDF |

## Основні результати

| Метод | Точність полів (14) |
|---|---|
| BERT-NER (ЛР5) | 17.9 % |
| LLM, N = 3 | 71.4 % |
| LLM, N = 5 | 17.9 % (Colab) / 25.0 % (n8n) |

Ключі API у репозиторії не зберігаються: у Colab — Secrets, у n8n — credential Header Auth.
