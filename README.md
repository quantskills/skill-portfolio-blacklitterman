<!-- LIANGSHUYUAN:BADGE:START -->
<div align="center">

[![量枢院](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2&message=Quant+Pivot+Academy&color=0f172a&style=for-the-badge)](https://lsy.quant789.com/)
[![期次](https://img.shields.io/static/v1?label=%E6%9C%9F%E6%AC%A1&message=%E9%87%8F%E6%9E%A2%E9%99%A2%E4%BA%8C%E6%9C%9F&color=0e6ba8&style=for-the-badge)](https://github.com/quantskills/LiangShuYuan)
[![成员](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2%E6%88%90%E5%91%98&message=%E6%9E%97%E6%9C%A8%E8%8C%82%E7%9B%9B%F0%9F%8C%B3&color=d97706&style=for-the-badge)](https://lsy.quant789.com/honors)

**🏛️ 量枢院（Quant Pivot Academy）共创成果** · **量枢院二期（2026年7月）** · 编号 `JUL-11` · 作者：**林木茂盛🌳**

量枢院是 PandaAI 生态中的 AI 量化研究共建社区 · [🏛️ 量枢院官网](https://lsy.quant789.com/) · [🏆 公开荣誉榜](https://lsy.quant789.com/honors) · [📚 全部往期成果](https://github.com/quantskills/LiangShuYuan) · [🌐 三平台策略展厅](https://quantskills.github.io/LiangShuYuan/)

</div>

---
<!-- LIANGSHUYUAN:BADGE:END -->

# skill-portfolio-blacklitterman

Claude Code skill for a daily Black-Litterman portfolio on 沪深300, driven by three factor views (Momentum / Reversal / Turnover). See `SKILL.md` for the full contract. Design lives in `docs/superpowers/specs/2026-07-29-portfolio-blacklitterman-design.md`; implementation plan in `docs/superpowers/plans/2026-07-29-portfolio-blacklitterman.md`.

## Quick start

```bash
export PANDA_DATA_USERNAME=...
export PANDA_DATA_PASSWORD=...
pip install -r requirements.txt
pytest tests/                                       # unit tests
python -m scripts.data --self-check --date 20260721 # field self-check
python scripts/portfolio.py --date 20260721         # single-day BL run
```

Outputs land in `output/portfolio_YYYYMMDD.csv` + `.md`.

## 发行与维护

本发行包按 [GPL-3.0-only](LICENSE) 分发。第三方依赖和数据仍受各自条款约束。QuantSkills 发布维护者为 [abgyjaguo](https://github.com/abgyjaguo)。

[English](README.en.md) · [Cursor、Claude Code、Codex、Hermes 与 OpenClaw 加载说明](agents/portable-loader.md)
