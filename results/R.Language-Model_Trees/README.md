# Appendix R: Language-Model Trees

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 37: Qwen2-1.5B LoRA trees | [`tab_llm.csv`](tab_llm.csv) | `scripts/11_llm.sh` (`llm/lora_cls_zoo.py`, `lora_cls_probe.py`) | rank 4: `../raw/llm/exp79/exp79_81_r4.log`, `../raw/llm/exp79_log_extract.txt`, `../raw/llm/exp81_log_extract.txt`, `../raw/llm/llm_cls/probe_*.json`. Rank 16: `../raw/llm/exp102/`, `../raw/llm/exp102_log_extract.txt`, `../raw/llm/llm_cls_r16/` |
