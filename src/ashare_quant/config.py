"""A股多因子科学选股 —— 配置。所有参数都可被环境变量覆盖。"""

from __future__ import annotations

import os


def _env(key: str, default):
    v = os.environ.get(key)
    if v is None or v == "":
        return default
    if isinstance(default, bool):
        return v.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(float(v))
    if isinstance(default, float):
        return float(v)
    return v


class Config:
    def __init__(self) -> None:
        # ---- 股票池范围 ----
        self.incl_bj: bool = _env("INCL_BJ", False)      # 是否包含北交所（默认排除，流动性差）
        self.min_listing_days: int = _env("MIN_LISTING_DAYS", 180)  # 排除上市不足 N 天（次新；IPO 首日无涨跌幅的暴涨会污染动量因子，60→180）
        self.exclude_st: bool = _env("EXCLUDE_ST", True) # 排除 ST / *ST / 退市
        # 剔除亏损股（2026-12 用户确认）：ROE<0 或净利<0 → 出局。质量因子 40% 权重下
        # 低质量票仍会被价值/动量顶进榜单（实测 Top15 曾现 ROE -7.75% 造纸股），
        # 亏损股必须硬剔除；数据缺失（NaN）不算亏损、不剔除。
        self.exclude_loss: bool = _env("EXCLUDE_LOSS", True)
        self.min_amount: float = _env("MIN_AMOUNT", 5e7) # 单日成交额下限(元)，流动性门槛，默认 5000 万
        self.min_float_cap: float = _env("MIN_FLOAT_CAP", 0.0)      # 流通市值下限(元)，默认不限
        self.exclude_negative_equity: bool = _env("EXCLUDE_NEG_EQUITY", True)  # 排除净资产为负(资不抵债)：其 ROE/PE 无意义
        # 按行业关键词剔除整块板块（如地产）。逗号分隔，命中行业名即剔除。
        self.exclude_industry_kw: list[str] = [k.strip() for k in
            os.environ.get("EXCLUDE_INDUSTRY_KW", "地产,房地产").split(",") if k.strip()]

        # ---- 选股 ----
        self.top_n: int = _env("TOPN", 50)               # 输出前 N 名
        # 盘中跑榜时把累计成交额折算成全日估算再卡 min_amount（否则一天两榜股票池漂移）
        self.amount_session_scale: bool = _env("AMOUNT_SESSION_SCALE", True)
        # 粗筛折让系数：clean_universe 用「盘中折算额 × 0.5」只剔明显垃圾股，
        # 权威门槛是 20 日均成交额 amt20（apply_liquidity_filter，零漂移、无外推误差）
        self.amount_coarse_ratio: float = _env("AMOUNT_COARSE_RATIO", 0.5)
        self.coarse_top: int = _env("COARSE_TOP", 100)   # 降级路径粗筛目标：东财失败时先粗筛 N 只，再 baostock 补齐基本面后精筛出 top_n
        self.size_neutral: bool = _env("SIZE_NEUTRAL", True)  # 市值中性化（回归残差口径，用流通市值）
        self.size_buckets: int = _env("SIZE_BUCKETS", 5) # 兼容旧配置：新版用回归残差，此值不再使用
        # 行业中性化所需的最小行业样本数：少于该数的行业不做哑变量（样本太窄，残差全是噪声）
        self.industry_min_n: int = _env("INDUSTRY_MIN_N", 10)
        # 组合约束：单行业最多占 Top 的 N 比例（0=关闭）。因子行业中性化只保证"行业内比较"，
        # 不限制组合里放多少只同行业票——旧版 Top50 曾出现 11 只银行（22%）的隐性行业押注。
        self.industry_cap_ratio: float = _env("INDUSTRY_CAP_RATIO", 0.20)
        self.industry_cap_min: int = _env("INDUSTRY_CAP_MIN", 2)   # 小 Top（如 TOPN=5）时至少允许 N 只

        # ---- 因子权重：语义 = 目标方差占比（variance share），不是线性加权系数 ----
        # 旧语义（线性系数）与实际影响力严重脱节：权重 0.40 vs 0.25，方差占比却是
        # 0.40²/0.25²=2.56 倍，再叠加中性化后各因子 sd 不齐（0.69~0.87），实测质量
        # 因子吃掉综合分 63% 的方差、动量只占 10%——名义五因子实际是"质量单因子"。
        # 现语义：这四个数 = 想要的目标方差占比，内部换算 exposure = sqrt(target)，
        # 且因子在"去极值→中性化→秩正态化"后按构造为单位 sd，故方差占比≈target。
        # 实际占比每次 run 都会打印（variance_attribution），可用它校验标定。
        # 标定依据（A股 20 日持有 + 日频重排、结合本仓库实测 IC 与因子相关性）：
        #   质量 0.40：长期最稳的溢价来源（ROE 水平+净利同比+低负债）；子因子已降维，
        #              共线不再虚增方差，故给到上限 40%（**必须配合亏损股剔除**，否则
        #              低质量票会被价值/动量顶进榜单）。
        #   价值 0.30：BP/EP 与质量相关性低（ρ≈0.18，实测），是真正的分散来源；A股
        #              2019-2021 弱、2022 后强，中长期有效。
        #   动量 0.15：12-1 剔了近月反转后才有效，但方差大、易被题材切换打断，只给
        #              15%——权重降低同时削弱了"追高"倾向。
        #   低波 0.15：防御端 alpha（低波异象，A股散户结构下稳定）；与价值 ρ=0.53
        #              有重叠，所以不能再高。
        # 换手率/流动性不再当 alpha（2026-12 修订）：低换手溢价 A股 2017 后衰减、
        # 与低波 ρ=0.60 重复计分、低换手票实盘容量差。改为可交易性硬约束
        # （min/max_turnover20 + min_amount），"关注度"只以放量抬升 heat_bonus 做
        # 小额加分，不再按换手率水平线性打分。
        self.w_value: float = _env("W_VALUE", 0.30)
        self.w_quality: float = _env("W_QUALITY", 0.40)
        self.w_momentum: float = _env("W_MOMENTUM", 0.15)
        self.w_lowvol: float = _env("W_LOWVOL", 0.15)
        self.w_liquidity: float = _env("W_LIQUIDITY", 0.0)   # 已降为约束，权重默认 0
        # 资金面/筹码面因子（2026-12 三件套）：默认 0 权重先攒 IC，验证有效后给权。
        # f_margin = 融资余额 20 日变化率（杠杆资金流入）；f_holder = 股东户数环比取负
        # （户数减少=筹码集中）。因子照常计算/存档，per_factor_ic 会给出单因子 IC。
        self.w_margin: float = _env("W_MARGIN", 0.0)
        self.w_holder: float = _env("W_HOLDER", 0.0)
        self.margin_window: int = _env("MARGIN_WINDOW", 20)    # 融资余额变化回看交易日
        # 低波与低换手合并槽位：默认关闭（换手率已退出打分）；True 可复现旧口径做 A/B。
        self.merge_lowrisk: bool = _env("MERGE_LOWRISK", False)

        # 质量因子内部子因子权重（对存在的列归一化后加权）。
        # 2026-12 降维：ROE / 毛利 / 净利同比 / 营收同比 本质都是"当期盈利能力"，
        # 实测综合分与三者的秩相关 0.50/0.40/0.36——共线指标各给一票等于同一信号
        # 投 3.5 次。默认只留 ROE（水平）+ 净利同比（成长）+ 负债率（杠杆）三项，
        # 毛利/营收同比权重置 0（仍计算、仍进档案与 AI 喂料，作为诊断而非打分项；
        # 想恢复给它们非零权重即可，或等 deepbt 验证后再启用）。
        self.quality_w: dict[str, float] = {
            "roe": _env("QUALITY_W_ROE", 1.0),
            "gross_margin": _env("QUALITY_W_GM", 0.0),
            "np_yoy": _env("QUALITY_W_NP", 0.5),
            "revenue_yoy": _env("QUALITY_W_REV", 0.0),   # f41 营收同比（最近季度）
            "debt": _env("QUALITY_W_DEBT", 0.5),         # f57 资产负债率（最近季度），取负
        }

        # ---- 因子处理规范（聚宽 CNE5 口径）----
        # 去极值：2.5σ 截断替代 1%/99% 分位——分位缩尾对 320% 这种极端涨幅仍留肥尾，
        # σ 截断按分布形状压极值。0=关闭（回退分位缩尾）。
        self.winsor_sigma: float = _env("WINSOR_SIGMA", 2.5)
        # 秩正态化（inverse normal transform）：横截面分位→正态反函数，抗肥尾。
        # 实测动量方差贡献 30.4%→20%、质量 28.7%→42.3%（质量自然恢复主导）。
        # False=旧 z-score。
        self.rank_normalize: bool = _env("RANK_NORMALIZE", True)
        # 行业中性化：因子在行业内去均值（银行和银行比），避免负债率/换手等
        # 天然带行业结构的因子全市场误杀。行业缺失的股票不做（保持原值）。
        self.industry_neutral: bool = _env("INDUSTRY_NEUTRAL", True)

        # 剔除涨停板（默认不剔）：涨停是实时盘口状态，封板可能随时打开，不代表全天不能买入。
        # 保留逻辑供想剔的用户开 EXCLUDE_LIMIT_UP=true；默认 False 不过度排除真实可买标的。
        self.exclude_limit_up: bool = _env("EXCLUDE_LIMIT_UP", False)

        # ---- 动量结构（P1：剔短期反转，避免单期动量踩 A 股反转陷阱）----
        # A股 ≤1 个月强反转、3-12 个月动量有效。单期 60 日动量夹在中间不上不下。
        # 用"中期动量 = 窗口内涨幅 − 近月涨幅"（12-1 式），在 cli 用已抓的 K 线收盘补算
        # ret_120 / ret_20 两列，动量因子优先取二者差。缺失时回退单期 ret_60。
        self.momentum_window: int = _env("MOMENTUM_WINDOW", 120)          # 中期动量回看交易日
        self.momentum_reverse_win: int = _env("MOMENTUM_REVERSE_WIN", 20) # 剔除的近月反转窗口
        # 动量与低波动天然相关(强势股通常低波动)，用两者组合后可加，此处保留可调。
        self.momentum_reverse_weight: float = _env("MOMENTUM_REVERSE_W", 1.0)

        # ---- 深检硬雷区排序惩罚（P0）----
        # 商誉/存贷双高/质押 等硬雷区此前只打"回避·雷区"标签、不影响排序，雷区股仍
        # 可按 score_adj 排进 Top。这里对硬雷区统一扣 risk_penalty，把它压出榜单，
        # 与清洗层剔 ST/负净资产的口径一致：雷区不是提示，是要付出排序代价。
        # 2026-12：权重 4.0→1.0 后所有深检离散加成 ÷4 重标度（否则加成会主宰排名）。
        # 硬雷区是排序代价而非提示：0.8 ≈ 综合分 0.7σ（score sd 由秩化后约 1.1），
        # 足以把"高分但踩雷"的票压出前 50，又不至于一票否决。
        self.risk_penalty: float = _env("RISK_PENALTY", 0.8)   # 硬雷区对 score_adj 的扣分

        # 因子相关性诊断：run 时打印价值/质量/动量/低波两两相关，暴露隐性重复计分。
        self.print_factor_corr: bool = _env("PRINT_FACTOR_CORR", True)

        # ---- 深度校验（基本面/成长/技术面/雷区）----
        # 深检池 = 2×top_n（默认 100）：精调加成(行业/基金/筹码/形态)只在深检过的
        # 股票上生效，若深检池与 top_n 等宽，加成只能“重排前 N”不能“换血”——
        # 纯分第 60 名再好的加成也进不了前 50。扩到 2×top_n 让精调层参与选择。
        # 深检并发 8 + 单只 5 请求，100 只 NAS 本地约几分钟，可接受。
        self.deep_top: int = _env("DEEP_TOP", 100)      # 深检池宽度（前 N 名综合分做深度校验）
        # 深检整体熔断(秒)：东财限流时单只深检几分钟，50只逐只串行会磨数小时。
        # 并发后仍保留熔断兜底，防止东财长时间抽风时整轮卡死。默认 20 分钟。
        self.deep_deadline: int = _env("DEEP_DEADLINE", 1200)
        # 深检并发线程数：东财 K线/F10 是独立 HTTP 请求，线程安全，可并行。
        # 默认 8 并发，50 只深检从"串行几十分钟"降到"几分钟"内完成，fund_bonus/chip_adj
        # 能覆盖全部 Top，避免"只有一半被深检、排名加成不一致"。
        self.deep_concurrency: int = _env("DEEP_CONCURRENCY", 8)
        # 单只深检的额外重试次数：东财瞬时抖动导致单只失败时，重试 N 次再放弃，
        # 减少"整段熔断前部分股票因一次抖动被跳过"。配合 deep_concurrency 使用。
        self.deep_retry_per_stock: int = _env("DEEP_RETRY_PER_STOCK", 2)
        # 深检失败自动重试：东财接口故障时深检为空，等一会东财恢复后重跑补深检，
        # 避免当日深检永久缺失。每次间隔秒数 × 次数（默认 5分×3次≈15分钟）。
        self.deep_retry_interval: int = _env("DEEP_RETRY_INTERVAL", 300)
        self.deep_retry_times: int = _env("DEEP_RETRY_TIMES", 3)
        self.roe_min: float = _env("ROE_MIN", 15.0)    # 连续3年ROE及格线(%)
        # ROE 稳定性：最近 4 个年报 ROE 的变异系数(标准差/均值) ≤ 此值 → "ROE稳定✓"。
        # 只做信号/解读素材，不改分（是否该进排序由 deepbt 回测验证后再定）。
        self.roe_cv_max: float = _env("ROE_CV_MAX", 0.35)
        self.cashflow_min: float = _env("CASHFLOW_MIN", 1.0)  # 经营现金/净利 及格线
        self.debt_max: float = _env("DEBT_MAX", 65.0)  # 资产负债率警戒(%)(银行/地产除外)
        self.goodwill_max: float = _env("GOODWILL_MAX", 0.20)  # 商誉/净资产 雷区阈值
        # 注意：质押依赖 akshare（pyproject 未声明），未安装则 pledge 恒为 None，
        # 该雷区在默认环境不生效（装了 akshare 才启用）。
        self.pledge_max: float = _env("PLEDGE_MAX", 0.3)       # 大股东质押率雷区阈值

        # ---- 历史60日真实波动率（低波动因子数据源）----
        self.vol_days: int = _env("VOL_DAYS", 60)      # 波动率回看天数
        # 并发 8→10、熔断 240→360s（2026-12）：12-10 实测 K 线覆盖仅 72%，
        # 28% 的票 turnover20/ret_120 缺失 → 流动性硬约束与 12-1 动量静默失效。
        # 2026-12-25 东财 push2 限流改造：并发 10 → 4（配合 fetch._throttle 全局限速
        # HTTP_MIN_INTERVAL=0.3s，全市场 3300 只 K 线约 17 分钟，比原来慢但不会触发封禁）。
        self.vol_concurrency: int = _env("VOL_CONCURRENCY", 4)  # 并行抓取线程数
        # 全市场K线抓取整体熔断(秒)：东财 push2his 故障时单只超时×重试×全市场会卡数小时，
        # 到点即用已抓到的部分继续。K线部分覆盖时缺失股票的低波因子归 0（中性，不引入
        # 单日振幅噪声）；仅当 vol_map 全空才回退当日振幅代理（见 factors._raw_lowvol）。
        # 2026-12-27 全局限速闸 0.3s/请求后，3300 只 K 线要 ~17 分钟：360s 会在 ~1200 只
        # 熔断（覆盖 36% < kline_required_min_cov 0.5 → 直接判降级），故放到 1500s。
        self.vol_kline_deadline: int = _env("VOL_KLINE_DEADLINE", 1500)
        self.vol_annualize: float = _env("VOL_ANNUALIZE", 252.0)  # 年化因子
        # K 线回看自然日：ret_120(120 交易日) 需要 ≥121 根，A股 1 自然年≈244 交易日。
        # 200 自然日只有 ~135 根，余量仅 14 根——一只票停牌几天 ret_120 就算不出来，
        # 动量因子被静默归 0（中性）。260 自然日≈175 根，留足余量。
        self.kline_lookback_days: int = _env("KLINE_LOOKBACK_DAYS", 260)
        # ---- K 线多源兜底（2026-12-19）：东财对家用出口 IP 阵发限封（全镜像 0.1s RST），
        # 12-15 覆盖掉到 20%、12-17/18 只有 65% → 流动性硬约束/低波/动量静默失效。
        # 源链：东财（主）→ baostock（turn/amount 精确，~0.23s/只，受预算约束）→ 腾讯（快，仅 close）。
        self.kline_fallback: bool = _env("KLINE_FALLBACK", True)
        self.kline_call_deadline: float = _env("KLINE_CALL_DEADLINE", 8.0)  # 单只东财请求上限(秒)
        # 预算 1200s：2026-12-19 在 NAS 实测 baostock 800 只 273s（含东财探测 ~20s）→
        # 0.31s/只，全市场 2955 只约 930s。1200s 保证东财全挂日也能靠 baostock 补齐
        # （全挂日 pull 约 17~19 分钟，仍远低于旧实现 23~43 分钟）
        self.kline_bs_budget: float = _env("KLINE_BS_BUDGET", 1200.0)       # baostock 补 K 线预算(秒)
        # ---- K 线源顺序（2026-12-28 起不再依赖 push2）----
        # 默认 tencent,sina,baostock,eastmoney：腾讯 newfqkline（含换手/成交额，双域名 +
        # 0.25s/发节流 + WAF 熔断）→ 新浪日 K（close+volume，换手用流通股本折算）→
        # baostock（精确但串行/并发会被拒登）→ 东财 push2his（NAS 出口 IP 已被限流，末位）。
        self.kline_src_order: str = _env("KLINE_SRC_ORDER", "tencent,sina,baostock,eastmoney")
        # 腾讯 K 线最小请求间隔(秒)：0.25 ≈ 4 req/s（WAF 阈值未知，保守；实测 35 req/s
        # 连发 ~60 发后被 501）；调大更安全，调小有被封 15 分钟的风险。
        self.kline_tx_min_interval: float = _env("KLINE_TX_MIN_INTERVAL", 0.25)
        self.kline_sina_min_interval: float = _env("KLINE_SINA_MIN_INTERVAL", 0.04)
        # 腾讯 WAF 命中后该域名冷却秒数（双域名，冷却一个另一个还能用）
        self.tencent_waf_cooldown: float = _env("TENCENT_WAF_COOLDOWN", 900.0)
        # ---- 快照源（2026-12-28）：tencent=腾讯行情+datacenter 拼装（0 次 push2，默认）；
        # eastmoney=旧 clist 路径（NAS 出口被 push2 限流时不可用，留作对比/回滚）----
        self.snapshot_src: str = (os.environ.get("SNAPSHOT_SRC") or "tencent").strip().lower()
        # 缺 K 线（turnover20 为 NaN）的票不进打分池：旧行为是低波记 0 中性 + 硬约束豁免，
        # 等于 43% 的池子没做可交易性过滤。仅当整体覆盖 ≥ kline_required_min_cov 时启用，
        # 避免全源都挂的日子把池子清空（那种日子走 degraded）。
        self.kline_required: bool = _env("KLINE_REQUIRED", True)
        self.kline_required_min_cov: float = _env("KLINE_REQUIRED_MIN_COV", 0.5)
        # 深检覆盖门禁：深检只完成 < deep_min_ratio×deep_top → baostock 补缺；仍 < deep_min_cov
        # → 当日标 degraded（不出台账，避免带病榜单进样本外样本）。
        self.deep_min_ratio: float = _env("DEEP_MIN_RATIO", 0.8)
        self.deep_min_cov: float = _env("DEEP_MIN_COV", 0.5)

        # ---- 静态基本面库（东财通日全市场落盘 / 东财挂日回填慢变因子）----
        # 行业/ROE/毛利率/净利/上市日 是季度级慢变数据，不必每日重抓。东财通时
        # save_static 落盘；东财挂(新浪源)时 load_static + merge_static 回填，让
        # quality 因子与 industry_bonus 在降级路径照样生效，避免退化成低PB银行刷屏。
        self.static_dir: str = _env("STATIC_DIR", os.path.join(".", "data", "static"))
        # 降级且无静态库(冷启动,只能 baostock 补齐)时，加绝对质量门槛赶走低价垃圾股：
        # 行业/ROE/净利缺失的不拦(避免误杀)，有值但 ROE<门槛 或 净利同比<门槛 的剔除。
        self.degraded_roe_min: float = _env("DEGRADED_ROE_MIN", 10.0)      # ROE 及格线(%)
        self.degraded_np_yoy_min: float = _env("DEGRADED_NP_YOY_MIN", 0.0) # 净利同比及格线(%)

        # ---- 深度校验并发 ----

        # ---- 大基金（国家队/社保/公募）持股加成 ----
        # 范围：前 fund_top_n 大股东（默认前二十大），按持股比例降序取。东财接口自带
        # 持股比例 HOLD_NUM_RATIO 与环比 CHANGE_RATIO，据此看大基金**持股比例环比**：
        #   增持/新进 → fund_bonus_new(高)；持平持有 → fund_bonus_hold(中)；减持 → fund_bonus_cut(负,压排名)。
        self.fund_top_n: int = _env("FUND_TOP_N", 20)          # 看前 N 大股东（原只前十大）
        # 2026-12：因子权重重标度 4.0→1.0，离散加成 ÷4 同步缩放，避免加成主宰排名
        self.fund_bonus_new: float = _env("FUND_BONUS_NEW", 0.125)   # 大基金本季增持/新进 → 分数加成
        self.fund_bonus_hold: float = _env("FUND_BONUS_HOLD", 0.0625)  # 大基金持平持有 → 分数加成
        self.fund_bonus_cut: float = _env("FUND_BONUS_CUT", -0.05)  # 大基金减持 → 扣分（环比为负）
        self.fund_change_thresh: float = _env("FUND_CHANGE_THRESH", 0.05)  # 环比增减判定阈值(%)
        # 北向持股（季度披露，2024-08 后无日频个股数据）：从十大股东里的
        # 「香港中央结算有限公司」读持股比例环比，作为深检层离散加成（不进全市场因子）。
        self.hkcc_keywords: list[str] = [k.strip() for k in
            os.environ.get("HKCC_KEYWORDS", "香港中央结算").split(",") if k.strip()]
        self.hkcc_thresh: float = _env("HKCC_THRESH", 0.3)      # 环比增减判定阈值(百分点)
        self.hkcc_bonus_up: float = _env("HKCC_BONUS_UP", 0.05)   # 北向增持 → 加分
        self.hkcc_bonus_down: float = _env("HKCC_BONUS_DOWN", -0.03)  # 北向减持 → 扣分
        self.fund_keywords: list[str] = [k.strip() for k in
            os.environ.get("FUND_KEYWORDS",
                "社保基金,全国社保,基本养老保险,养老金,中央汇金,证金,中国证券金融,"
                "国家集成电路产业投资基金,大基金,中国国有企业结构调整基金").split(",") if k.strip()]

        # ---- 筹码位置（追高风险 / 主力浮盈机会）----
        # 核心逻辑：价格远高于筹码成本线 或 获利盘过高 → 多数持仓者浮盈巨大 → 接盘风险(减分)；
        #           基本面好且价格贴近成本线(主力浮盈小/浮亏) → 抛压小、机会大(加分)。
        self.chip_pen_dev: float = _env("CHIP_PEN_DEV", 0.20)      # 价/成本线 超过此值开始追高惩罚
        self.chip_pen_profit: float = _env("CHIP_PEN_PROFIT", 0.85)  # 获利盘 超过此比例开始接盘惩罚
        # 惩罚的斜率与上限（2026-12 修）：此前惩罚公式硬编码在旧 4.0 量纲
        # （(dev-0.2)*2.0，上限 2.0），而加分已 ÷4 到 0.15——惩罚是加分的 8~13 倍，
        # 相当于"追高即一票否决"（score sd 0.47 时 -2.0 = -4.3σ）。现按 score sd≈1.1
        # 的暴露标定：单边惩罚上限 0.5 / 0.25，总计 ≤0.75（≈0.7σ），比加分（0.25）
        # 重一点以体现抛压风险，但不再主宰排名。
        self.chip_pen_slope: float = _env("CHIP_PEN_SLOPE", 0.5)
        self.chip_pen_cap: float = _env("CHIP_PEN_CAP", 0.5)
        self.chip_pen_profit_slope: float = _env("CHIP_PEN_PROFIT_SLOPE", 1.0)
        self.chip_pen_profit_cap: float = _env("CHIP_PEN_PROFIT_CAP", 0.25)
        self.chip_bonus_dev: float = _env("CHIP_BONUS_DEV", 0.10)  # 价格贴近成本线 ±此范围内算"主力浮盈小"
        self.chip_bonus: float = _env("CHIP_BONUS", 0.15)           # 贴成本+基本面好 → 加分（÷4 重标度）
        self.chip_bonus_dip: float = _env("CHIP_BONUS_DIP", 0.1)   # 主力明显浮亏+基本面好 → 加分(超跌机会)
        # 筹码"贴成本/追高"打标阈值：0.2 = 单次加分上限量级（贴成本 0.15+集中 0.1>0.2 才打标）。
        # 2026-12 前徽章与 deepbt 用的是 0.4（旧 4.0 量纲），÷4 后永不成立 → 改成配置项。
        self.chip_tag_bonus: float = _env("CHIP_TAG_BONUS", 0.2)
        # 筹码集中度（三角分布法）：90%筹码价带收窄程度。
        # 高度集中(conc90<阈值) + 基本面好 → 主力锁仓、抛压小，给加分。
        self.chip_conc_tight = _env("CHIP_CONC_TIGHT", 0.15)    # 90%筹码集中度低于此值视为"筹码集中"
        self.chip_bonus_conc = _env("CHIP_BONUS_CONC", 0.1)     # 筹码集中+基本面好 → 加分（÷4 重标度）

        # ---- 结构形态策略（回踩年线 / 平台突破）----
        # 作为深检的补充买点信号，命中且基本面达标时给综合分加分。
        self.pattern_enable = _env("PATTERN_ENABLE", True)       # 是否启用结构形态策略
        self.pattern_bonus = _env("PATTERN_BONUS", 0.075)        # 命中任一结构形态 → 加分（÷4 重标度）
        self.pattern_yearly_days = _env("PATTERN_YEARLY_DAYS", 60)   # 回踩年线回看天数
        self.pattern_platform_days = _env("PATTERN_PLATFORM_DAYS", 60)  # 平台突破回看天数
        # 平台突破的放量成交额门槛：深检只跑综合分前50名(已过 min_amount=5000万清洗)，
        # 这里再叠一道绝对额会把中小盘的平台突破形态"错杀"（同样形态,30亿流通市值 2亿=6.7%
        # 换手过热,而100亿的 2亿=2%正常）。默认 0 表示信任 min_amount、不再额外卡额；
        # 想收紧就设 PATTERN_MIN_AMOUNT=2e8。参考：可改用相对换手率(暂未实现)。
        self.pattern_min_amount = _env("PATTERN_MIN_AMOUNT", 0.0)     # 平台突破额外成交额下限(元)

        # ---- 行业 / 产业政策因子 ----
        # 命中国家规划/政策扶持的行业关键词时，给综合分加成（行业贝塔之外的产业逻辑）。
        # 名单可在环境变量 INDUSTRY_BONUS_KW 里改（逗号分隔，按行业名子串匹配）。
        self.industry_bonus_kw: list[str] = [k.strip() for k in
            os.environ.get("INDUSTRY_BONUS_KW",
                "半导体,芯片,集成电路,人工智能,算力,光模块,PCB,机器人,高端装备,新能源,光伏,储能,"
                "锂电池,钠电池,风电,电网,特高压,军工,国防,航天,卫星,低空经济,商业航天,"
                "创新药,医疗器械,生物科技,信创,国产软件,操作系统,数据要素,云计算,网络安全,"
                "量子科技,工业软件,减速器,一体化压铸,固态电池,氢能源,碳纤维,稀土,算力服务器").split(",")
            if k.strip()]
        # 命中产业政策时的综合分加成。0.3→0.075（÷4 重标度，与新权重量纲一致）：
        # 离散加分量级与 z-score 因子(±3)不同量纲，过高会让 Top 在热门行业(半导体/算力)
        # 高度抱团、贝塔集中、回撤被行业放大。0.075 是产业逻辑的轻倾斜。
        self.industry_bonus: float = _env("INDUSTRY_BONUS", 0.075)

        # ---- 财务三期加权（基本面深度校验口径） ----
        # 取最近 3 个报告期，按 w0(最新)/w1/w2 加权，权重可调，建议和为 1.0。
        self.fin_w: tuple[float, float, float] = (
            _env("FIN_W0", 0.6), _env("FIN_W1", 0.2), _env("FIN_W2", 0.2))

        # ---- AI 解读（可选，OpenAI 兼容接口）----
        self.ai_base_url: str = os.environ.get("AI_BASE_URL") or "https://api.openai.com/v1"
        self.ai_api_key: str = os.environ.get("AI_API_KEY", "")
        self.ai_model: str = os.environ.get("AI_MODEL", "gpt-4o-mini")
        # 采样温度：0 = 确定性输出（2026-12-09 修：0.4 下同票跨 run 解读不同，
        # "优质/一般"档位翻来覆去。AI 卡一致性优先于文采）
        self.ai_temperature: float = _env("AI_TEMPERATURE", 0.0)
        # 备用模型（与主模型共用同一 AI_BASE_URL / AI_API_KEY，逗号分隔，按序兜底）。
        # 主模型超时/5xx/4xx/空响应时自动切下一个，避免整段 AI 解读降级成程序摘要
        # （2026-12-21 NVIDIA 400、12-22 前多次 Read timed out）。例：'modelA,modelB'。
        self.ai_fallback_models: list[str] = [
            m.strip() for m in (os.environ.get("AI_FALLBACK_MODELS") or "").split(",") if m.strip()
        ]
        self.ai_timeout: int = _env("AI_TIMEOUT", 90)
        # 流式请求：默认关。2026-12-11 实测：当前 NVIDIA 模型流式返回的 JSON 不完整
        # （digest 两次解析失败），非流式一次成功——NVIDIA 这类推理型托管模型别开。
        # 对 SSE 支持完好的服务可 AI_STREAM=1 打开（chunk 到达即续期，长生成不被整段超时）。
        self.ai_stream: bool = _env("AI_STREAM", False)
        # 推理模型（deepseek-reasoner/nemotron-bolt 等）思考过程很长，max_tokens 太小
        # 会被思考吃光导致 content 为空——给足输出预算（默认 8192，可调 AI_MAX_TOKENS）。
        self.ai_max_tokens: int = _env("AI_MAX_TOKENS", 8192)
        # content 为空时是否用 reasoning_content 兜底。默认否：思考过程不是可交付解读，
        # 宁可报错提示；个别把正文放在思考字段的兼容服务可设 AI_USE_REASONING_CONTENT=1。
        self.ai_use_reasoning: bool = _env("AI_USE_REASONING_CONTENT", False)
        # 多角色 AI（借鉴 TradingAgents 的“独立分析师→交易员辩论→风控→组合经理”结构）：
        # 开=多轮角色扮演生成更审慎的解读；关=单次总解读
        self.ai_multi_role: bool = _env("AI_MULTI_ROLE", True)
        # AI 解读覆盖的股票数：0=全部 top（默认）。限制数量可压输入 token 与注意力稀释。
        self.ai_cover: int = _env("AI_COVER", 0)
        # AI 分层解读：前 N 只输出"估值行 + 深度数字行"两行（重点标的），其余只输出一行速览。
        # 数据全喂 50 只会稀释模型对每只的关注，重点标的给足数字、其余归类即可。
        self.ai_deep_top: int = _env("AI_DEEP_TOP", 10)

        # ---- AI 解读输出形态（v7：程序给事实与纪律，AI 给判断）----
        # digest = 结论先行 + 程序 TOP10 解读 + AI 自选补充 + 黄金坑/价值陷阱（默认，
        #          网页/md/飞书都只推它）；full = 旧三节长文（基本面/技术/终审），只归档不推送。
        self.ai_style: str = (os.environ.get("AI_STYLE") or "digest").strip().lower()
        # 解读正文上限（字，去空白）：用户约束 ≤8000。超限先要求模型压缩重写一次，仍超则截断并标注。
        self.ai_digest_chars: int = _env("AI_DIGEST_CHARS", 8000)
        # 程序 TOP N（事实包里的重点标的，确定性排序：档位 优质>一般>有雷，再按精调分）
        self.ai_focus_n: int = _env("AI_FOCUS_N", 10)
        # AI 自选上限（AI 自己评的重点，与程序 TOP N 重合部分渲染时去重）
        self.ai_cand_n: int = _env("AI_CAND_N", 10)

        # ---- 量比过滤（不进加权分，只做剔除/加分）----
        # 量比=当日量/过去5日均量，单日情绪噪声大，做加权因子会让排名日频跳动。
        # 用法：量比≥vol_ratio_exclude 且当日涨幅≥vol_ratio_exclude_pct → 当日过热追高，清洗层剔除；
        #       量比在 [vol_ratio_bonus_lo, vol_ratio_bonus_hi] 且深检形态命中 → 深检层加分（温和放量确认）。
        self.vol_ratio_filter: bool = _env("VOL_RATIO_FILTER", True)
        self.vol_ratio_exclude: float = _env("VOL_RATIO_EXCLUDE", 3.0)
        self.vol_ratio_exclude_pct: float = _env("VOL_RATIO_EXCLUDE_PCT", 5.0)
        self.vol_ratio_bonus_lo: float = _env("VOL_RATIO_BONUS_LO", 1.2)
        self.vol_ratio_bonus_hi: float = _env("VOL_RATIO_BONUS_HI", 2.5)
        self.vol_ratio_bonus: float = _env("VOL_RATIO_BONUS", 0.05)  # 缩放后的小额确认加分

        # ---- 流动性因子数据（仅诊断用，已退出打分）----
        # 20 日换手率均值：东财 K 线 f61 有换手，pull 并行抓取算均值；缺失/降级路径
        # 回退当日换手（新浪快照 turnover），再缺归 0（中性）。
        self.liquidity_window: int = _env("LIQUIDITY_WINDOW", 20)

        # ---- 流动性硬约束（2026-12：换手率从"低换手 alpha"降为可交易性门槛）----
        # 逻辑：换手率高低不是收益方向信号，只决定"能不能上车/下车"——
        #   太低 = 僵尸股（买不满、卖不掉，回测收益拿不到）；
        #   太高 = 游资投机/拥挤（次日反转、滑点大、容易被闷杀）。
        # 两端都只做区间约束，不进打分。单位 %（turnover20 本身是百分数）；0 = 关闭该侧。
        self.min_turnover20: float = _env("MIN_TURNOVER20", 0.5)    # 20日均换手下限(%)
        self.max_turnover20: float = _env("MAX_TURNOVER20", 15.0)   # 20日均换手上限(%)
        # 暴涨暴跌剔除（对齐 InStock「低ATR成长」口径）：20 日日均|日收益| ≥ vol_cap(%)
        # 说明该票日内/隔日巨震，属题材炒作而非"低波防御"，打分体系给不出稳定排序。
        # absr20 由 fetch_pool_kline_stats 从收盘序列算出；缺列（降级路径）时跳过此项。
        self.exclude_volatile: bool = _env("EXCLUDE_VOLATILE", True)
        self.vol_cap: float = _env("VOL_CAP", 10.0)                 # 日均绝对涨跌幅上限(%)
        self.vol_cap_window: int = _env("VOL_CAP_WINDOW", 20)

        # ---- 热度信号（关注度抬升；替代旧的"低换手 = 好"方向性打分）----
        # 5日均换手 / 20日均换手 ≥ heat_ratio 且当日量比 ≥ heat_vol_ratio → 资金关注度
        # 正在抬升（与 InStock「放量上涨」同源）。只给小额加分，不构成主要排序依据。
        self.heat_ratio: float = _env("HEAT_RATIO", 1.3)
        self.heat_vol_ratio: float = _env("HEAT_VOL_RATIO", 1.5)
        self.heat_bonus: float = _env("HEAT_BONUS", 0.10)           # σ 单位小额加分

        # ---- ROE 口径保护（P1-2）----
        # 东财 clist f37 是"净资产收益率(加权)"，亏损/未盈利公司可能出现 +115% 这类
        # 异常值（与 F10 最新报告期 ROEJQ 打架，如 -U 标记公司）。f37 超出
        # [roe_clamp_min, roe_clamp_max] 视为口径异常，质量因子置 NaN（宁缺勿错）。
        self.roe_clamp_min: float = _env("ROE_CLAMP_MIN", -50.0)
        self.roe_clamp_max: float = _env("ROE_CLAMP_MAX", 100.0)

        # ---- 组合约束（P0，2026-12）----
        # 单票权重上限：等权 Top50 = 2%/只，本不触顶；但它保证小 Top（TOPN<34）与
        # 行业配额缩放后不会出现单票超配。上限之外的资金留现金（收益按 0 计）。
        self.max_weight: float = _env("MAX_WEIGHT", 0.03)
        # 基准（P0）：csi500=中证500 000905（默认，与 Top50 中大盘持仓口径最接近）；
        # csi_all=中证全指 000985（覆盖全 A 含中小盘）；300500=沪深300 与 中证500 各半；
        # pool=旧口径（打分池等权），仅当指数数据缺失时自动回退。
        self.benchmark: str = (os.environ.get("BENCHMARK") or "csi500").strip().lower()

        # ---- point-in-time 财务对齐（P0，2026-12）----
        # 回测按「notice_date ≤ 快照日」取当时已披露的财报；晚于快照日的自动回溯
        # 上一期。财务面板由 NAS 拉取任务从东财业绩报表 + 资产负债表批量落盘。
        self.pit_enabled: bool = _env("PIT_ENABLED", True)
        self.pit_periods: int = _env("PIT_PERIODS", 8)       # 回看报告期数（8 期=2 年）
        self.pit_cache_hours: float = _env("PIT_CACHE_HOURS", 20.0)
        self.benchmark_cache_hours: float = _env("BENCHMARK_CACHE_HOURS", 6.0)

        # ---- 当日数据仓库新鲜度（2026-12 收紧）----
        # 触发条件：当日 + eastmoney + success + 更新时间距今 ≤ FRESH_WINDOW_HOURS
        # + 更新时间在北京时间当日 09:45 之后（开盘后 15 分钟才认新鲜）。
        # 1h 窗口：NAS 10:00 落库 → Actions 10:0x dispatch 正常命中；watchdog 下午
        # 补跑落库 → dispatch 需在落库后 1h 内才命中，超窗口走保险重拉（可接受，
        # fast 模式 ~2 分钟判死）。防"隔夜旧库被当成当日新鲜"。
        self.fresh_window_hours: float = _env("FRESH_WINDOW_HOURS", 1.0)
        self.fresh_after_bj: str = _env("FRESH_AFTER_BJ", "09:45")  # 北京时间 HH:MM

        # ---- 回测（2026-12）----
        # 单边交易成本近似（印花税+佣金+滑点），回测分组收益扣 2×单边（多空两端）。
        # 20 日持仓周期假设一次买卖；近似值，报告注明非真实净值。
        self.bt_cost_per_side: float = _env("BT_COST_PER_SIDE", 0.0015)
        # 可交易性过滤（2026-12）：涨停/跌停日按不可成交剔除（A股不能做空，涨停买不进、
        # 跌停卖不出；一字板尤甚）。需要价格面板带 pct/name 列（新存档有，旧存档自动跳过）。
        self.bt_exclude_limit: bool = _env("BT_EXCLUDE_LIMIT", True)
        self.bt_limit_tol: float = _env("BT_LIMIT_TOL", 0.5)   # 距涨停板价容差(%)
        # IC/IR 滚动加权：需要 ≥60 日历史才有统计意义，默认关；单因子 IC 分解表先输出。
        self.icir_weighted: bool = _env("ICIR_WEIGHTED", False)
        # 成本敏感性测试的档位（单边，元/元）：报告主周期超额在各档成本下的表现。
        self.bt_cost_levels: tuple = (0.0, 0.001, 0.0015, 0.0025, 0.004)
        # 策略健康度闸门：历史天数不足只提示；主周期 IC<0 且多头占优不足 → 红条警告。
        self.health_min_days: int = _env("HEALTH_MIN_DAYS", 20)
        self.health_hit_warn: float = _env("HEALTH_HIT_WARN", 0.45)

        # ---- 交易成本模型（P2-9，2026-12）----
        # 旧的固定 bt_cost_per_side=15bp/边 与真实费用差 3 倍（见 cost.py 头注释）。
        # tiered = 真实费用(佣金万1含最低5元 + 过户0.001% + 经手0.00341% + 印花税0.05%卖出)
        #          + 平方根冲击 k·σ·sqrt(交易额/20日均额)，逐票分档后按权重加权。
        # fixed  = 完全沿用旧口径（对照组/回退用）。
        self.bt_cost_mode: str = _env("BT_COST_MODE", "tiered")
        self.bt_aum: float = _env("BT_AUM", 1e5)                # 组合资金量(元)，默认 10 万
        self.bt_commission_bp: float = _env("BT_COMMISSION_BP", 1.0)   # 佣金 万1/边（2026-12 用户券商费率）
        self.bt_min_commission: float = _env("BT_MIN_COMMISSION", 5.0)  # 最低佣金 5 元/笔
        self.bt_transfer_bp: float = _env("BT_TRANSFER_BP", 0.1)        # 过户费 0.001%/边
        self.bt_handling_bp: float = _env("BT_HANDLING_BP", 0.34)       # 经手费 0.00341%/边
        self.bt_stamp_bp: float = _env("BT_STAMP_BP", 5.0)              # 印花税 0.05%（仅卖出）
        self.bt_impact_k: float = _env("BT_IMPACT_K", 1.0)              # 冲击成本系数
        self.bt_adv_cap: float = _env("BT_ADV_CAP", 0.10)               # 容量：单票≤ADV×此值
        # 资金量阶梯（元）：报告披露同一批持仓在不同资金量下的成本与净超额。
        self.bt_aum_levels: tuple = (1e5, 1e6, 5e6, 2e7)
        # 净值曲线：20 日重叠持仓的最大点数（抽样稀疏化，防止 HTML 过大）
        self.nav_max_points: int = _env("NAV_MAX_POINTS", 120)

        # ---- 口径修正（2026-12-11 复盘落地）----
        # 成本按每期真实换手摊销：excess_net = excess − 换手 × 全仓往返成本。
        # 旧口径每期全扣一次全仓往返，horizon=1 且换手 36% 时高估约 2 倍（见 backtest.run_backtest）。
        # 置 0 可回到旧的全扣口径（历史对照用）。
        self.bt_cost_turnover_adj: bool = _env("BT_COST_TURNOVER_ADJ", True)
        # 低基数利润判据（P1-3）：np_yoy 超过此值 且 ROE 低于此值 → 视为低基数/非主营，
        # 质量因子的 roe/np_yoy 置 NaN（与 oneoff_profit 同处理）。成因：去年利润接近 0 时
        # 同比爆表（歌华有线 +7146%、ROE 0.98% 进 Top2），旧判据要求"营收负增长"才拦。
        self.oneoff_npy_growth: float = _env("ONEOFF_NPY_GROWTH", 200.0)
        self.oneoff_roe_max: float = _env("ONEOFF_ROE_MAX", 5.0)
        # 影子权重（P1-7）：低波对价值/质量/动量回归取残差后再打分，产出 score_shadow 与
        # 榜单重叠度供观察；**不参与生产选股**（样本 <40 个已结算批次前不切权重）。
        self.shadow_orth_lowvol: bool = _env("SHADOW_ORTH_LOWVOL", True)

        # ---- 数据质量日报（P3-11，2026-12）----
        # 必须在 clean_universe **之前**的原始快照上做：清洗会把停牌/亏损/低成交额
        # 整行剔掉，存档快照里 PE≤0 与停牌永远是 0 条（实测 2026-12-11），查不出问题。
        self.quality_enabled: bool = _env("QUALITY_ENABLED", True)
        self.quality_hist_rows: int = _env("QUALITY_HIST_ROWS", 5)   # 与近 N 日基线比
        self.quality_row_tol: float = _env("QUALITY_ROW_TOL", 0.15)  # 行数波动容忍
        self.quality_miss_jump_pp: float = _env("QUALITY_MISS_JUMP_PP", 5.0)  # 缺失率跃升(pp)
        # 无价/零价占比上限：停牌常态 1-6%（2026-12-10 实测 341/5567=6.1%），
        # 阈值设 15% —— 只有"整批价格缺失"才算数据不可用，否则每天都误报 fail。
        self.quality_price_missing_max: float = _env("QUALITY_PRICE_MISSING_MAX", 0.15)
        self.quality_pe_le0_max: float = _env("QUALITY_PE_LE0_MAX", 0.30)   # 亏损股占比上限
        self.quality_median_jump: float = _env("QUALITY_MEDIAN_JUMP", 0.30) # 中位数字段突变

        # ---- paper 台账（P3-13，2026-12）----
        # 每日榜单写一条不可变记录，N 个交易日后结算：这是检验"这套东西有没有用"的
        # 唯一样本外硬证据（回测是样本内，且只有 13 天）。
        self.paper_enabled: bool = _env("PAPER_ENABLED", True)
        self.paper_dir: str = os.environ.get("PAPER_DIR", os.path.join(".", "data", "paper"))
        self.paper_horizon: int = _env("PAPER_HORIZON", 20)   # 结算持有期（交易日）


        # ---- 回测 / 历史 ----
        self.history_dir: str = os.path.join(".", "data", "history")
        self.report_dir: str = os.path.join(".", "reports")
        self.docs_dir: str = os.path.join(".", "docs")
        # 当日数据仓库：东财拉取任务(NAS)每日落盘，分析任务(Actions)读它出报告。
        # 库内放当日全市场快照 + Top 深检信号 + meta/backtest + manifest（"当日是否更新"标志）。
        self.dailydb_dir: str = os.environ.get("DAILYDB_DIR", os.path.join(".", "data", "dailydb"))
        # 东财拉取重试：429/5xx 时停 N 秒重试，最多 N 次（默认 4 次 × 200s = 800s 兜底）。
        self.pull_retry_times: int = _env("PULL_RETRY_TIMES", 4)
        self.pull_retry_interval: int = _env("PULL_RETRY_INTERVAL", 200)

    def snapshot_fields(self) -> list[str]:
        return [
            "f2", "f3", "f6", "f7", "f8", "f9", "f10",
            "f12", "f14", "f18", "f20", "f21", "f23", "f24",
            "f25", "f26", "f37", "f40", "f41", "f45", "f46",
            "f49", "f50", "f57", "f100",
        ]

    def market_fs(self) -> str:
        """东财 clist 的市场筛选串：深主板+创业板+沪主板+科创板（可选北交所）。"""
        base = ["m:0+t:6", "m:0+t:80", "m:1+t:2", "m:1+t:23"]
        if self.incl_bj:
            base.append("m:0+t:81+s:2048")
        return ",".join(base)


def weights_label(meta: dict) -> str:
    """权重展示串（2026-12 语义：目标方差占比，跳过权重为 0 的因子）。
    md/html/飞书/AI 共用，避免各写一套。换手率已退出打分（w_liquidity=0 不展示）。"""
    def pct(k):
        v = meta.get(k)
        return f"{float(v) * 100:.0f}%" if isinstance(v, (int, float)) else "—"
    if meta.get("merge_lowrisk", False):
        lr = meta.get("w_lowrisk")
        lr_s = (f"{float(lr) * 100:.0f}%" if isinstance(lr, (int, float))
                else f"{pct('w_lowvol')}+{pct('w_liquidity')}")
        parts = [f"价值{pct('w_value')}", f"质量{pct('w_quality')}",
                 f"动量{pct('w_momentum')}", f"低波+低换手{lr_s}"]
    else:
        names = [("w_value", "价值"), ("w_quality", "质量"),
                 ("w_momentum", "动量"), ("w_lowvol", "低波"),
                 ("w_liquidity", "低换手")]
        parts = [f"{n}{pct(k)}" for k, n in names
                 if isinstance(meta.get(k), (int, float)) and float(meta[k]) > 0]
    return "·".join(parts)


def health_label(bt: dict) -> tuple[str, str]:
    """回测健康度 → (级别, 说明)。级别: ok/review/warn/fail/unknown。"""
    h = (bt or {}).get("health") or {}
    return str(h.get("status", "unknown")), str(h.get("reason", ""))


config = Config()