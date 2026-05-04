<!-- VERSION: 1.0.0 -->

Return a single strict JSON object and no extra text.

Schema:
{
  "strategy": "string, at least 50 chars",
  "recommendations": [
    {"item_code": "string", "reason": "string"}
  ],
  "cited_doc_ids": ["string"]
}
