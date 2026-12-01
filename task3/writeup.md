# Task 3 Write-up: PandasAI Accuracy, Failure Modes, and Guardrails

Using **PandasAI** with `gpt-3.5-turbo` worked reliably on structured aggregation and filtering questions over clean tabular columns—such as computing total revenue by region or quarter, finding top-performing categories, and returning concise summary tables or numeric metrics. Column-name inspection on upload also made suggested questions practical and context-aware.

However, PandasAI can struggle or hallucinate in several scenarios: ambiguous phrasing when multiple numeric or date columns exist, uncleaned strings or missing values in uploaded CSV/Excel files, multi-step logic requiring custom chart formatting, or when generated code assumes column names that differ slightly from the dataset. In addition, executing dynamically generated code without validation carries risk if untrusted files or overly complex queries are passed.

To add practical guardrails in a production app, I would:
1. Validate uploaded file schema, row/column limits, and missing values before querying, and normalize column names cleanly.
2. Restrict or inspect generated code execution in a sandboxed environment with clear `try/except` error handling and fallback Plotly visualizations.
3. Require grounded column references in prompts and display the underlying result/table so users can verify numbers before making business decisions.
