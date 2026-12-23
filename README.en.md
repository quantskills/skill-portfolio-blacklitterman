# skill-portfolio-blacklitterman

[简体中文](README.md)

Black-Litterman 组合优化 —— 用户问「跑一下 BL 组合」「基于视图的组合权重」「相对沪深300 的主动配置」「动量/反转/换手视图对权重的影响」类问题时触发。以沪深300 指数权重为先验，用动量/反转/换手率三条因子视图更新，输出长权重组合，按「样式② 结构化播报」呈现给用户。

## Usage

Read the [SKILL.md](SKILL.md) for the input schema, parameter choices, commands and expected outputs. Follow the examples in the [project guide](README.md) with data you are authorized to use. Verify timestamps, coverage, units and missing values before interpreting a result.

## Limitations

This community project supports research and education. Its results depend on data availability, assumptions and sample selection. Historical results cannot establish future returns. This is not investment advice.

## Distribution and maintenance

This distribution uses [GPL-3.0-only](LICENSE). Third-party data and dependencies retain their own terms. The QuantSkills release is maintained by [abgyjaguo](https://github.com/abgyjaguo).

[Runtime instructions for Cursor, Claude Code, Codex, Hermes and OpenClaw](agents/portable-loader.md)
