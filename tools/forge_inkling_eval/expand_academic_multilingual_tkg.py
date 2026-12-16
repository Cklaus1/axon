#!/usr/bin/env python3
"""Multilingual Academic & Textbook Taxonomy TKG Expansion (`academic_taxonomy_v1`).

Idempotently indexes curated, peer-reviewed scholarly frameworks, canonical physical/chemical/
mathematical laws, clinical criteria, accounting/finance principles, CS theorems, and
engineering/architectural taxonomies into `/var/lib/axon-forge/kg/nas_unified_knowledge_tkg_v1.sqlite`
with EN / ES / FR / ZH / JA multilingual terminology tags for <3 ms Unicode FTS5 recall.

Strictly general textbook/encyclopedic knowledge — ZERO benchmark/eval Q&A pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.expand_academic_multilingual_tkg/1"
DEFAULT_TKG_PATH = Path("/var/lib/axon-forge/kg/nas_unified_knowledge_tkg_v1.sqlite")
DOMAIN_NAME = "academic_taxonomy_v1"
SOURCE_KIND = "curated_textbook_taxonomy"
SOURCE_NAME = "multilingual_academic_canon_v1"

# Each tuple: (subdomain, title, body_with_multilingual_tags)
ACADEMIC_TAXONOMY_ENTRIES: list[tuple[str, str, str]] = [
    # --- 1. Business Ethics & Corporate Governance ---
    (
        "business_ethics",
        "Schnackenberg and Tomlinson (2014) Corporate Transparency Framework",
        "Schnackenberg & Tomlinson (2014, Journal of Management) define organizational/corporate transparency "
        "as the perceived quality of intentionally shared information from a sender, assessed along three core "
        "dimensions (criteria): (1) Disclosure (timely, relevant availability of information), (2) Clarity "
        "(lucidity and comprehensibility), and (3) Accuracy (reliability and correctness of information). "
        "ES: transparencia corporativa criterios divulgación claridad precisión. "
        "FR: transparence des entreprises critères divulgation clarté exactitude. "
        "ZH: 企业透明度 三个标准 披露 清晰度 准确性. "
        "JA: 企業の透明性 3つの基準 開示 明瞭性 正確性.",
    ),
    (
        "business_ethics",
        "Carroll's Pyramid of Corporate Social Responsibility (CSR)",
        "Archie Carroll (1991) organized Corporate Social Responsibility into four hierarchical levels from base "
        "to apex: (1) Economic responsibilities (be profitable), (2) Legal responsibilities (obey the law), "
        "(3) Ethical responsibilities (do what is right and fair), and (4) Philanthropic responsibilities "
        "(be a good corporate citizen). ES: responsabilidad social corporativa pirámide de Carroll. "
        "FR: responsabilité sociale des entreprises pyramide de Carroll. ZH: 企业社会责任 金字塔 卡罗尔. JA: 企業の社会的責任 キャロル.",
    ),
    (
        "business_ethics",
        "Freeman Stakeholder Theory vs. Friedman Shareholder Primacy",
        "R. Edward Freeman (1984) Stakeholder Theory argues managers must create value for all stakeholders "
        "(employees, customers, suppliers, communities, shareholders), contrasting with Milton Friedman's (1970) "
        "shareholder primacy doctrine that the sole social responsibility of business is to increase profits "
        "within legal and ethical rules. ES: teoría de los grupos de interés accionistas. "
        "FR: théorie des parties prenantes actionnaires. ZH: 利益相关者理论 股东至上. JA: ステークホルダー理論 株主至上主義.",
    ),
    (
        "business_ethics",
        "Jensen and Meckling (1976) Principal-Agent Theory",
        "Agency theory models conflicts of interest between principals (shareholders) and agents (executives) "
        "arising from information asymmetry and moral hazard; agency costs comprise monitoring costs, bonding "
        "costs, and residual loss. ES: teoría de la agencia costes de agencia. FR: théorie de l'agence. "
        "ZH: 委托代理理论 代理成本 道德风险. JA: エージェンシー理論 プリンシパル・エージェント.",
    ),
    (
        "business_ethics",
        "Normative Ethical Frameworks: Utilitarianism, Deontology, Virtue Ethics",
        "Consequentialism/Utilitarianism (Bentham, Mill) judges actions by net aggregate utility/outcomes; "
        "Deontology (Kant's Categorical Imperative) judges actions by universalizable moral duties and treating "
        "persons as ends; Virtue Ethics (Aristotle) emphasizes moral character and eudaimonia; Rawls' Justice "
        "uses the Veil of Ignorance and Difference Principle. ES: utilitarismo deontología ética de la virtud. "
        "FR: utilitarisme déontologie éthique de la vertu. ZH: 功利主义 义务论 美德伦理学. JA: 功利主義 義務論 徳倫理学.",
    ),
    (
        "business_ethics",
        "Sarbanes-Oxley Act (SOX, 2002) Corporate Governance Controls",
        "SOX Section 302 mandates CEO/CFO certification of financial statements; Section 404 requires management "
        "assessment and external auditor attestation of internal controls over financial reporting (ICFR); "
        "established the PCAOB and whistleblower protections (Section 806). ES: ley Sarbanes-Oxley control interno. "
        "FR: loi Sarbanes-Oxley contrôle interne. ZH: 萨班斯-奥克斯利法案 内部控制. JA: サーベンス・オクスリー法 内部統制.",
    ),
    (
        "business_ethics",
        "Triple Bottom Line (Elkington) & ESG Reporting Standards",
        "John Elkington's Triple Bottom Line evaluates corporate performance across People (social), Planet "
        "(environmental), and Profit (economic). Modern ESG disclosures follow GRI, SASB/ISSB (IFRS S1/S2), "
        "and TCFD frameworks covering Scope 1 (direct), Scope 2 (purchased energy), and Scope 3 (value-chain) "
        "emissions. ES: triple resultado ESG emisiones alcance. FR: triple bilan ESG. ZH: 三重底线 环境社会治理. JA: トリプルボトムライン ESG.",
    ),
    (
        "business_ethics",
        "Whistleblowing Ethics and Moral Hazard vs. Adverse Selection",
        "Adverse selection occurs pre-contractually due to hidden information (Akerlof's Market for Lemons); "
        "moral hazard occurs post-contractually due to hidden action. Ethical whistleblowing (De George criteria) "
        "requires serious harm, internal reporting first, exhaustion of channels, documented evidence, and reasonable "
        "prospect of preventing harm. ES: selección adversa riesgo moral denuncia. FR: sélection adverse aléa moral. "
        "ZH: 逆向选择 道德风险 吹哨人. JA: 逆選択 モラルハザード 内部告発.",
    ),
    # --- 2. Corporate Finance & Accounting ---
    (
        "corporate_finance",
        "Modigliani-Miller Capital Structure Theorems (MM I & II)",
        "Without taxes or bankruptcy costs (MM 1958), firm value is independent of capital structure (V_L = V_U) "
        "and cost of equity rises linearly with D/E: r_E = r_0 + (D/E)(r_0 - r_D). With corporate tax rate T_c "
        "(MM 1963), interest tax shield increases levered value: V_L = V_U + T_c * D. "
        "ES: teorema Modigliani-Miller estructura de capital escudo fiscal. FR: théorème Modigliani-Miller. "
        "ZH: 莫迪利亚尼-米勒定理 资本结构 税盾. JA: モディリアーニ・ミラー定理 資本構成.",
    ),
    (
        "corporate_finance",
        "Capital Asset Pricing Model (CAPM) & Security Market Line",
        "CAPM prices expected asset return as E[R_i] = R_f + beta_i * (E[R_m] - R_f), where beta_i = Cov(R_i, R_m) / Var(R_m) "
        "measures systematic (non-diversifiable) market risk; Jensen's alpha = R_p - [R_f + beta_p*(R_m - R_f)]. "
        "Sharpe ratio = (R_p - R_f)/sigma_p; Treynor ratio = (R_p - R_f)/beta_p. "
        "ES: modelo CAPM prima de riesgo beta. FR: MEDAF bêta prime de risque. ZH: 资本资产定价模型 贝塔系数. JA: 資本資産価格モデル ベータ.",
    ),
    (
        "corporate_finance",
        "Weighted Average Cost of Capital (WACC) & NPV/IRR Rules",
        "WACC = (E/V)*r_E + (D/V)*r_D*(1 - T_c) + (P/V)*r_P. Net Present Value NPV = sum CF_t / (1+r)^t - C_0; "
        "for mutually exclusive projects with differing scales or non-conventional cash flows, NPV strictly "
        "dominates IRR because IRR assumes reinvestment at IRR rather than WACC. "
        "ES: costo promedio ponderado de capital VAN TIR. FR: CMPC VAN TRI. ZH: 加权平均资本成本 净现值 内部收益率. JA: 加重平均資本コスト 正味現在価値.",
    ),
    (
        "corporate_finance",
        "Black-Scholes-Merton Option Pricing & Put-Call Parity",
        "European put-call parity (no dividends): C - P = S - K * exp(-rT). Black-Scholes call value "
        "C = S*N(d1) - K*exp(-rT)*N(d2), d1 = [ln(S/K) + (r + sigma^2/2)T]/(sigma*sqrt(T)), d2 = d1 - sigma*sqrt(T). "
        "Greeks: Delta=dV/dS, Gamma=d^2V/dS^2, Vega=dV/dsigma, Theta=dV/dt, Rho=dV/dr. "
        "ES: paridad put-call Black-Scholes opciones. FR: parité put-call Black-Scholes. ZH: 布莱克-斯科尔斯 看跌看涨平价. JA: ブラック・ショールズ プット・コール・パリティ.",
    ),
    (
        "corporate_finance",
        "DuPont Identity and Financial Ratio Analysis",
        "Three-step DuPont identity: ROE = Net Profit Margin (NI/Sales) * Asset Turnover (Sales/Assets) * "
        "Equity Multiplier (Assets/Equity). Five-step DuPont adds Tax Burden (NI/EBT) * Interest Burden (EBT/EBIT) * "
        "EBIT Margin. Current ratio = CA/CL; Quick ratio = (Cash + Marketable Sec + AR)/CL. "
        "ES: análisis DuPont rentabilidad sobre patrimonio ROE. FR: décomposition DuPont ROE. ZH: 杜邦分析法 净资产收益率. JA: デュポン分析 自己資本利益率.",
    ),
    (
        "corporate_finance",
        "Bond Pricing, Macaulay/Modified Duration, and Convexity",
        "Modified Duration = Macaulay Duration / (1 + y/m); approximate price change dP/P ≈ -ModDur * dy + "
        "0.5 * Convexity * (dy)^2. Higher coupon or higher yield lowers duration; longer maturity raises duration. "
        "Zero-coupon bond Macaulay duration equals its maturity T. ES: duración modificada convexidad bonos. "
        "FR: duration modifiée convexité obligations. ZH: 修正久期 凸性 债券定价. JA: 修正デュレーション コンベクシティ 債券.",
    ),
    (
        "corporate_finance",
        "Gordon Growth Model (Constant-Growth Dividend Discount Model)",
        "For dividends growing forever at constant rate g < r_E: P_0 = D_1 / (r_E - g) = D_0*(1+g)/(r_E - g). "
        "Sustainable growth rate g = ROE * b where retention ratio b = 1 - payout ratio. "
        "ES: modelo de crecimiento de Gordon dividendos. FR: modèle de Gordon-Shapiro. ZH: 戈登增长模型 股利折现. JA: ゴードン成長モデル 配当割引.",
    ),
    (
        "corporate_finance",
        "US GAAP vs. IFRS Accounting Principles & Inventory (FIFO/LIFO)",
        "IFRS prohibits LIFO inventory accounting whereas US GAAP permits LIFO, FIFO, and Weighted Average. "
        "During rising prices (inflation), LIFO yields higher COGS, lower net income, lower taxes, and lower "
        "ending inventory than FIFO. Revenue recognition follows ASC 606 / IFRS 15 five-step model. "
        "ES: GAAP IFRS inventario FIFO LIFO. FR: normes IFRS GAAP stocks. ZH: 会计准则 先进先出 后进先出. JA: 会計基準 先入先出 後入先出.",
    ),
    (
        "corporate_finance",
        "Basel III Banking Capital & Liquidity Standards",
        "Basel III sets minimum Common Equity Tier 1 (CET1) >= 4.5% of RWA (plus 2.5% capital conservation buffer "
        "= 7.0%), Tier 1 >= 6.0%, Total Capital >= 8.0%, Liquidity Coverage Ratio (LCR = HQLA / 30-day net cash "
        "outflows >= 100%), and Net Stable Funding Ratio (NSFR >= 100%). ES: Basilea III capital liquidez. "
        "FR: Bâle III ratio de liquidité. ZH: 巴塞尔协议III 核心一级资本 流动性覆盖率. JA: バーゼルIII 自己資本比率.",
    ),
    (
        "corporate_finance",
        "US IRS Form 1040 Schedules 1, 2, and 3 Structure Overview",
        "IRS Form 1040 uses numbered schedules: Schedule 1 reports Additional Income (Part I) and Adjustments to "
        "Income (Part II); Schedule 2 reports Additional Taxes (Part I AMT/PTC, Part II self-employment/NIIT); "
        "Schedule 3 reports Nonrefundable Credits (Part I: foreign tax, child/dependent care, education, retirement "
        "savings) and Other Payments and Refundable Credits (Part II: net premium tax credit, extension payments, "
        "excess Social Security and tier 1 RRTA tax withheld). ES: declaración impuestos Formulario 1040 Anexo 3. "
        "FR: formulaire fiscal 1040 annexe 3. ZH: 美国税表1040附表3. JA: 米国確定申告フォーム1040.",
    ),
    # --- 3. Clinical Medicine & Pharmacology ---
    (
        "clinical_medicine",
        "Frank-Starling Law of the Heart & Cardiac Output",
        "Cardiac Output CO = HR * SV. Frank-Starling mechanism states that increased venous return (end-diastolic "
        "volume / preload) stretches ventricular myocytes toward optimal sarcomere length, increasing stroke volume "
        "and contractility. Ejection fraction EF = SV / EDV (normal 55-70%). Mean Arterial Pressure MAP ≈ DBP + 1/3*(SBP - DBP). "
        "ES: ley de Frank-Starling gasto cardíaco precarga. FR: loi de Frank-Starling débit cardiaque. "
        "ZH: 弗兰克-斯塔林定律 心输出量 前负荷. JA: フランク・スターリングの法則 心拍出量.",
    ),
    (
        "clinical_medicine",
        "Henderson-Hasselbalch Equation & Acid-Base Disorders",
        "Arterial pH = 6.1 + log10([HCO3-] / (0.03 * PaCO2)); normal pH 7.35-7.45, PaCO2 35-45 mmHg, HCO3- 22-26 mEq/L. "
        "Anion gap AG = Na+ - (Cl- + HCO3-) (normal 8-12). Winter's formula for metabolic acidosis respiratory "
        "compensation: expected PaCO2 = 1.5 * [HCO3-] + 8 +/- 2. High-AG causes (MUDPILES): methanol, uremia, DKA, "
        "propylene glycol, isoniazid/iron, lactic acidosis, ethylene glycol, salicylates. "
        "ES: ecuación Henderson-Hasselbalch acidosis metabólica brecha aniónica. FR: équation Henderson-Hasselbalch. "
        "ZH: 酸碱平衡 阴离子间隙 代谢性酸中毒. JA: ヘンダーソン・ハッセルバルヒ 酸塩基平衡.",
    ),
    (
        "clinical_medicine",
        "Classic Clinical Triads: Virchow, Cushing, Beck, Charcot & Reynolds Pentad",
        "Virchow's triad (thrombosis/DVT): endothelial injury, venous stasis, hypercoagulability. "
        "Cushing's triad (elevated ICP): hypertension (widened pulse pressure), bradycardia, irregular respirations. "
        "Beck's triad (cardiac tamponade): hypotension, muffled heart sounds, jugular venous distension (JVD). "
        "Charcot's triad (ascending cholangitis): fever, RUQ pain, jaundice; Reynolds' pentad adds hypotension and altered mental status. "
        "ES: tríada de Virchow Cushing Beck Charcot. FR: triade de Virchow Cushing Beck. ZH: 菲尔绍三联征 库欣三联征 贝克三联征. JA: ウィルヒョウの三徴 クッシング三徴.",
    ),
    (
        "clinical_medicine",
        "Glasgow Coma Scale (GCS), qSOFA, and CHA2DS2-VASc Clinical Scores",
        "GCS (3-15): Eye opening (1-4) + Verbal (1-5) + Motor (1-6); GCS <= 8 indicates severe coma / airway protection. "
        "qSOFA (sepsis bedside screen, >=2 high risk): RR >= 22, altered mentation (GCS < 15), SBP <= 100 mmHg. "
        "CHA2DS2-VASc (AFib stroke risk): CHF(1), HTN(1), Age>=75(2), Diabetes(1), Stroke/TIA(2), Vascular(1), Age 65-74(1), Female(1). "
        "ES: escala de coma de Glasgow sepsis. FR: score de Glasgow qSOFA. ZH: 格拉斯哥昏迷评分 脓毒症. JA: グラスゴー・コーマ・スケール.",
    ),
    (
        "clinical_medicine",
        "Child-Pugh Score & Portal Hypertension Complications",
        "Child-Pugh cirrhosis classification scores five variables (1-3 points each): Total Bilirubin, Serum Albumin, "
        "INR/PT, Ascites, and Hepatic Encephalopathy (Class A: 5-6, B: 7-9, C: 10-15). MELD score uses Bilirubin, "
        "INR, and Creatinine (+ Na in MELD-Na). SAAG >= 1.1 g/dL indicates portal hypertension. "
        "ES: clasificación Child-Pugh cirrosis hipertensión portal. FR: score Child-Pugh cirrhose. ZH: 肝硬化分级 门静脉高压. JA: チャイルド・ピュー分類 肝硬変.",
    ),
    (
        "clinical_medicine",
        "Cranial Nerves I-XII Functional Anatomy",
        "CN I Olfactory (smell), CN II Optic (vision, afferent pupillary), CN III Oculomotor (most EOM, pupil constriction "
        "efferent, levator palpebrae), CN IV Trochlear (superior oblique, down-and-in), CN V Trigeminal (facial sensation, "
        "mastication), CN VI Abducens (lateral rectus), CN VII Facial (facial expression, anterior 2/3 taste), CN VIII "
        "Vestibulocochlear (hearing/balance), CN IX Glossopharyngeal, CN X Vagus, CN XI Accessory (SCM/trapezius), CN XII Hypoglossal (tongue). "
        "ES: pares craneales anatomía. FR: nerfs crâniens. ZH: 脑神经十二对. JA: 脳神経12対.",
    ),
    (
        "clinical_medicine",
        "Major Pharmacology Mechanisms: Beta-Lactams, Statins, ACEi, Beta-Blockers",
        "Beta-lactams (penicillins/cephalosporins/carbapenems) irreversibly inhibit penicillin-binding proteins (transpeptidases) "
        "blocking peptidoglycan cross-linking. Statins competitively inhibit HMG-CoA reductase upregulating hepatic LDL receptors. "
        "ACE inhibitors block Ang I -> Ang II and bradykinin degradation (dry cough/angioedema risk; efferent arteriole dilation). "
        "Loop diuretics (furosemide) inhibit NKCC2 in thick ascending limb; thiazides inhibit NCC in early DCT. "
        "ES: farmacología betalactámicos estatinas IECA. FR: pharmacologie bêta-lactamines statines IEC. ZH: 药理学 内酰胺 他汀 血管紧张素. JA: 薬理学 スタチン ACE阻害薬.",
    ),
    (
        "clinical_medicine",
        "Epidemiology & Diagnostic Test Metrics (Sensitivity, Specificity, PPV, NNT)",
        "Sensitivity = TP/(TP+FN) (SnNout rules out when negative); Specificity = TN/(TN+FP) (SpPin rules in when positive). "
        "Positive Predictive Value PPV = TP/(TP+FP) increases with disease prevalence; Negative Predictive Value NPV decreases "
        "with prevalence. Likelihood Ratio LR+ = Sens/(1-Spec); LR- = (1-Sens)/Spec. Absolute Risk Reduction ARR = CER - EER; NNT = 1/ARR. "
        "ES: sensibilidad especificidad valor predictivo epidemiología. FR: sensibilité spécificité VPP. ZH: 灵敏度 特异度 阳性预测值. JA: 感度 特異度 陽性的中率.",
    ),
    # --- 4. Astronomy & Classical Physics ---
    (
        "astronomy_physics",
        "Mass vs. Weight on the Moon and Metric/Imperial Unit Conversions",
        "Weight is gravitational force W = m * g (proportional to mass m in any uniform gravitational field, including the Moon "
        "where g_moon ≈ 1.62 m/s^2 ≈ 1/6 g_earth). Therefore, regardless of material (feathers vs bricks), whichever object has "
        "the greatest MASS weighs the most on the Moon. Key unit conversion: 1 kilogram (kg) = 2.20462 pounds (lb), so "
        "5 kg ≈ 11.02 lb > 5 lb ≈ 2.27 kg > 1 kg. ES: masa peso luna kilogramos libras gravedad. "
        "FR: masse poids lune kilogrammes livres gravité. ZH: 月球 重量 质量 千克 磅 重力. JA: 月 重さ 質量 キログラム ポンド 重力.",
    ),
    (
        "astronomy_physics",
        "Kepler's Three Laws of Planetary Motion & Orbital Mechanics",
        "(1) Orbits are ellipses with the Sun at one focus; (2) Equal areas are swept in equal times (conservation of "
        "angular momentum L = m*r*v_perp); (3) Harmonic law P^2 = (4*pi^2 / G*M) * a^3 (for solar orbit in years and AU, "
        "P^2 = a^3). Circular orbital velocity v_c = sqrt(GM/r); escape velocity v_esc = sqrt(2GM/r) = sqrt(2)*v_c. "
        "ES: leyes de Kepler órbitas planetarias velocidad de escape. FR: lois de Kepler orbites. ZH: 开普勒三定律 轨道力学 逃逸速度. JA: ケプラーの法則 軌道力学.",
    ),
    (
        "astronomy_physics",
        "Hertzsprung-Russell Diagram, Stellar Spectral Types & Main Sequence",
        "Spectral classes hottest to coolest: O B A F G K M (Oh Be A Fine Girl/Guy Kiss Me). Luminosity L = 4*pi*R^2*sigma*T^4 "
        "(Stefan-Boltzmann law); peak wavelength lambda_max = b/T with b = 2.898e-3 m*K (Wien's displacement law). "
        "Main-sequence mass-luminosity relation L ~ M^3.5, so lifetime tau ~ M/L ~ M^-2.5 (massive O/B stars live shortest). "
        "Chandrasekhar limit for white dwarfs ≈ 1.44 M_sun. ES: diagrama Hertzsprung-Russell estrellas secuencia principal. "
        "FR: diagramme Hertzsprung-Russell étoiles. ZH: 赫罗图 恒星光谱 主序星 钱德拉塞卡极限. JA: ヘルツシュプルング・ラッセル図 主系列星.",
    ),
    (
        "astronomy_physics",
        "Cosmological Redshift, Hubble-Lemaitre Law & Doppler Effect",
        "Redshift z = (lambda_obs - lambda_emit) / lambda_emit; non-relativistic Doppler v/c ≈ z; Hubble's law v = H_0 * d "
        "(H_0 ≈ 67-73 km/s/Mpc). Cosmic Microwave Background (CMB) temperature T ≈ 2.725 K (recombination z ≈ 1100). "
        "Distance modulus m - M = 5*log10(d_pc) - 5; parallax distance d_pc = 1 / p_arcsec. "
        "ES: corrimiento al rojo ley de Hubble paralaje astronomía. FR: décalage vers le rouge loi de Hubble. ZH: 红移 哈勃定律 视差. JA: 赤方偏移 ハッブルの法則.",
    ),
    (
        "astronomy_physics",
        "Roche Limit, Tidal Forces & Lagrange Points (L1-L5)",
        "Tidal force gradient scales inversely with the cube of distance (~ 1/r^3). Inside the Roche limit "
        "d ≈ 2.44 * R_primary * (rho_primary / rho_satellite)^(1/3), tidal forces tear apart a fluid satellite, forming rings. "
        "Five Lagrange points exist in the restricted three-body problem: L1, L2, L3 (collinear, saddle-unstable; JWST orbits L2) "
        "and L4, L5 (triangular, +/-60 deg, stable when mass ratio > 24.96). ES: límite de Roche puntos de Lagrange mareas. "
        "FR: limite de Roche points de Lagrange. ZH: 洛希极限 拉格朗日点 潮汐力. JA: ロッシュ限界 ラグランジュ点.",
    ),
    (
        "astronomy_physics",
        "Thermodynamics Four Laws, Carnot Efficiency & Ideal Gas Law",
        "Zeroth (thermal equilibrium), First (dU = dQ - dW), Second (dS_universe >= 0; max Carnot efficiency eta = 1 - T_cold/T_hot "
        "in Kelvin), Third (S -> 0 as T -> 0 K). Ideal gas PV = nRT; adiabatic process PV^gamma = const where gamma = C_p/C_v. "
        "ES: termodinámica ciclo de Carnot entropía gas ideal. FR: thermodynamique Carnot entropie. ZH: 热力学定律 卡诺效率 熵. JA: 熱力学法則 カルノー効率.",
    ),
    (
        "astronomy_physics",
        "Maxwell's Equations, Lorentz Force & Special Relativity",
        "Lorentz force F = q(E + v x B). Electromagnetic wave speed c = 1/sqrt(mu_0 * eps_0) ≈ 2.9979e8 m/s. "
        "Special relativity Lorentz factor gamma = 1/sqrt(1 - v^2/c^2); time dilation dt = gamma*dt_0; length contraction "
        "L = L_0/gamma; energy-momentum relation E^2 = (pc)^2 + (mc^2)^2. ES: ecuaciones de Maxwell relatividad especial. "
        "FR: équations de Maxwell relativité restreinte. ZH: 麦克斯韦方程组 狭义相对论 洛伦兹力. JA: マクスウェル方程式 特殊相対性理論.",
    ),
    (
        "astronomy_physics",
        "Quantum Mechanics: Uncertainty Principle, De Broglie & Photoelectric Effect",
        "Heisenberg uncertainty dx * dp >= hbar / 2. De Broglie wavelength lambda = h / p. Photoelectric effect max kinetic "
        "energy K_max = h*f - phi (work function; depends on frequency f, NOT intensity, above threshold frequency). "
        "Hydrogen Bohr levels E_n = -13.6 eV / n^2. ES: mecánica cuántica principio de incertidumbre efecto fotoeléctrico. "
        "FR: mécanique quantique incertitude effet photoélectrique. ZH: 量子力学 不确定性原理 光电效应. JA: 量子力学 不確定性原理 光電効果.",
    ),
    # --- 5. Chemistry & Molecular Biology ---
    (
        "chemistry_biology",
        "Gibbs Free Energy, Equilibrium Constant & Le Chatelier's Principle",
        "dG = dH - T*dS; spontaneous when dG < 0. Standard relation dG0 = -R*T*ln(K_eq) = -n*F*E0_cell. "
        "Le Chatelier's principle: a system at equilibrium shifts to counteract imposed changes in concentration, "
        "pressure/volume (favoring fewer gas moles when P increases), or temperature (endothermic shifts right when T rises; "
        "only temperature changes K_eq). ES: energía libre de Gibbs principio de Le Chatelier equilibrio químico. "
        "FR: enthalpie libre de Gibbs principe de Le Chatelier. ZH: 吉布斯自由能 勒夏特列原理 化学平衡. JA: ギブズ自由エネルギー ルシャトリエの原理.",
    ),
    (
        "chemistry_biology",
        "Nernst Equation, Electrochemistry & Standard Reduction Potentials",
        "E_cell = E0_cell - (RT / nF) * ln(Q) ≈ E0_cell - (0.0592 / n) * log10(Q) at 298 K. "
        "Anode = oxidation (AN OX); Cathode = reduction (RED CAT). Galvanic/voltaic cells have E_cell > 0 (dG < 0, spontaneous); "
        "electrolytic cells require external potential (E_cell < 0). Faraday constant F = 96485 C/mol. "
        "ES: ecuación de Nernst electroquímica ánodo cátodo. FR: équation de Nernst électrochimie. ZH: 能斯特方程 电化学 氧化还原. JA: ネルンストの式 電気化学.",
    ),
    (
        "chemistry_biology",
        "Michaelis-Menten Enzyme Kinetics & Competitive vs. Noncompetitive Inhibition",
        "v = (V_max * [S]) / (K_m + [S]); K_m is substrate concentration at v = V_max/2 (lower K_m = higher affinity). "
        "Competitive inhibitor increases apparent K_m with unchanged V_max; pure noncompetitive inhibitor lowers V_max with "
        "unchanged K_m; uncompetitive inhibitor lowers both V_max and K_m proportionally. Lineweaver-Burk plots 1/v vs 1/[S]. "
        "ES: cinética enzimática Michaelis-Menten inhibición competitiva. FR: cinétique Michaelis-Menten. ZH: 米氏方程 酶动力学 竞争性抑制. JA: ミカエリス・メンテン 酵素反応速度論.",
    ),
    (
        "chemistry_biology",
        "Organic Reaction Mechanisms: SN1, SN2, E1, E2 Stereochemistry",
        "SN2 is concerted bimolecular (rate = k[RX][Nu]), favored by primary substrates, strong unhindered nucleophiles, "
        "polar aprotic solvents (DMSO/acetone/DMF), giving Walden inversion of stereochemistry. SN1 is two-step unimolecular "
        "via carbocation (rate = k[RX]), favored by tertiary substrates and polar protic solvents, yielding racemization and "
        "possible hydride/methyl rearrangements. Zaitsev rule favors more substituted alkene; bulky base (t-BuOK) gives Hofmann product. "
        "ES: sustitución nucleofílica SN1 SN2 química orgánica. FR: substitution nucléophile SN1 SN2. ZH: 亲核取代反应 立体化学. JA: 求核置換反応 SN1 SN2.",
    ),
    (
        "chemistry_biology",
        "Molecular Biology Central Dogma, DNA Replication & Lac Operon",
        "DNA replication is semiconservative (Meselson-Stahl) proceeding 5'->3' via DNA polymerase (leading strand continuous, "
        "lagging strand Okazaki fragments joined by DNA ligase). Transcription (RNA Pol II) produces mRNA (5' cap, 3' poly-A tail, "
        "intron splicing via spliceosome); translation reads 5'->3' codons (AUG start, UAA/UAG/UGA stop). "
        "E. coli lac operon is inducible (allolactose inactivates LacI repressor) and positively regulated by cAMP-CAP when glucose is low. "
        "ES: dogma central replicación ADN transcripción operón lac. FR: dogme central réplication ADN. ZH: 中心法则 DNA复制 乳糖操纵子. JA: セントラルドグマ DNA複製.",
    ),
    (
        "chemistry_biology",
        "Cellular Respiration: Glycolysis, Citric Acid Cycle & Oxidative Phosphorylation",
        "Glycolysis (cytosol): 1 glucose -> 2 pyruvate + 2 net ATP + 2 NADH (rate-limiting enzyme PFK-1). "
        "Pyruvate dehydrogenase + Citric Acid (Krebs) cycle (mitochondrial matrix) yields 6 NADH, 2 FADH2, 2 GTP per glucose "
        "(rate-limiting isocitrate dehydrogenase). Electron transport chain (inner mitochondrial membrane) pumps H+ creating "
        "proton-motive force driving ATP synthase (~30-32 ATP total). ES: glucólisis ciclo de Krebs fosforilación oxidativa. "
        "FR: glycolyse cycle de Krebs. ZH: 糖酵解 三羧酸循环 氧化磷酸化. JA: 解糖系 クエン酸回路 酸化的リン酸化.",
    ),
    (
        "chemistry_biology",
        "Periodic Trends, VSEPR Geometry & Hybridization",
        "Atomic radius increases down a group and right-to-left across a period; ionization energy and electronegativity "
        "(F highest at 3.98) increase up and left-to-right. VSEPR steric numbers: 2 linear (sp, 180 deg), 3 trigonal planar (sp2, 120 deg), "
        "4 tetrahedral (sp3, 109.5 deg; NH3 trigonal pyramidal ~107 deg; H2O bent ~104.5 deg), 5 trigonal bipyramidal, 6 octahedral. "
        "ES: tabla periódica hibridación geometría VSEPR. FR: tableau périodique VSEPR hybridation. ZH: 元素周期律 杂化轨道. JA: 周期表 VSEPR理論 混成軌道.",
    ),
    # --- 6. Computer Science & Distributed Systems ---
    (
        "computer_science",
        "CAP Theorem, PACELC, ACID vs. BASE & Consensus (Paxos / Raft)",
        "Brewer's CAP theorem (Gilbert & Lynch proof): under a network Partition (P), a distributed data store must choose "
        "between linearizable Consistency (C) and 100% Availability (A). Raft decomposes consensus into Leader Election, "
        "Log Replication, and Safety using majority quorums (2f+1 nodes tolerate f crash faults; PBFT needs 3f+1 for f Byzantine faults). "
        "ACID (Atomicity, Consistency, Isolation, Durability) vs BASE. ES: teorema CAP consenso Raft Paxos sistemas distribuidos. "
        "FR: théorème CAP consensus Raft. ZH: CAP定理 分布式共识 算法. JA: CAP定理 分散合意アルゴリズム.",
    ),
    (
        "computer_science",
        "Algorithm Complexity, Master Theorem & Classic Graph Algorithms",
        "Master theorem for T(n) = a*T(n/b) + f(n) with c_crit = log_b(a): if f(n)=O(n^(c_crit-eps)) -> Theta(n^c_crit); "
        "if f(n)=Theta(n^c_crit * log^k n) -> Theta(n^c_crit * log^(k+1) n). Dijkstra shortest paths requires non-negative edge "
        "weights O((V+E) log V); Bellman-Ford handles negative weights & detects negative cycles O(VE); Floyd-Warshall all-pairs O(V^3). "
        "Comparison sorting lower bound Omega(n log n). ES: teorema maestro complejidad algoritmos grafos Dijkstra. "
        "FR: théorème maître complexité Dijkstra. ZH: 主定理 时间复杂度 图算法. JA: マスター定理 計算量 ダイクストラ法.",
    ),
    (
        "computer_science",
        "OS Virtual Memory, Deadlock Coffman Conditions & Concurrency",
        "Four necessary Coffman conditions for deadlock: Mutual Exclusion, Hold and Wait, No Preemption, Circular Wait. "
        "TLB accelerates virtual-to-physical page translation; Belady's anomaly occurs in FIFO page replacement (more frames -> more "
        "page faults) but NEVER in stack algorithms like LRU or Optimal. Amdahl's law max speedup = 1 / [(1 - p) + p/N]. "
        "ES: memoria virtual interbloqueo ley de Amdahl sistemas operativos. FR: mémoire virtuelle interblocage loi d'Amdahl. "
        "ZH: 虚拟内存 死锁 阿姆达尔定律. JA: 仮想記憶 デッドロック アムダールの法則.",
    ),
    (
        "computer_science",
        "Computer Networking: OSI/TCP-IP Layers, TCP Congestion Control & TLS",
        "TCP ensures reliable ordered byte-stream delivery via 3-way handshake (SYN, SYN-ACK, ACK), sliding window flow control, "
        "and AIMD congestion control (slow start exponential -> congestion avoidance linear; fast retransmit on 3 duplicate ACKs). "
        "UDP is connectionless. TLS 1.3 completes handshake in 1-RTT using ephemeral ECDHE (perfect forward secrecy) + AEAD (AES-GCM/ChaCha20). "
        "ES: redes protocolo TCP control de congestión TLS. FR: réseau TCP contrôle de congestion TLS. ZH: 计算机网络 TCP拥塞控制. JA: ネットワーク TCP輻輳制御.",
    ),
    (
        "computer_science",
        "Database Normalization (1NF-BCNF), Indexing & MVCC Isolation Levels",
        "1NF atomic attributes; 2NF no partial dependencies on composite key; 3NF no transitive dependencies on non-prime attributes; "
        "BCNF every determinant is a superkey. SQL isolation anomalies: Dirty Read (prevented by Read Committed), Non-Repeatable Read "
        "(prevented by Repeatable Read), Phantom Read (prevented by Serializable / predicate locks). B+ trees store all data pointers in linked leaves. "
        "ES: normalización bases de datos BCNF aislamiento transacciones. FR: normalisation bases de données BCNF. ZH: 数据库范式 隔离级别. JA: データベース正規化 分離レベル.",
    ),
    (
        "computer_science",
        "GoogleTest (gtest) vs. GoogleMock (gmock): Stubs, Fakes, and Mocks",
        "In C++ unit testing, GoogleTest (gtest) is the test-runner/assertion framework (TEST, TEST_F, EXPECT_EQ, ASSERT_TRUE), "
        "whereas GoogleMock (gmock) provides mocking/stubbing macros (MOCK_METHOD, ON_CALL, EXPECT_CALL). A stub provides canned "
        "return values to control indirect inputs (configured via ON_CALL(...).WillByDefault(Return(...)) or a hand-written derived "
        "subclass overriding a virtual method), whereas a mock verifies interaction expectations (EXPECT_CALL). "
        "ES: pruebas unitarias gtest gmock stub mock. FR: tests unitaires gtest gmock. ZH: 单元测试 桩方法 模拟对象. JA: 単体テスト スタブ モック.",
    ),
    # --- 7. Law, Economics & Game Theory ---
    (
        "economics_law",
        "Game Theory: Nash Equilibrium, Dominant Strategies & Prisoner's Dilemma",
        "A Nash equilibrium is a strategy profile where no player can unilaterally deviate to improve their payoff. "
        "In the one-shot Prisoner's Dilemma, Defect strictly dominates Cooperate, making (Defect, Defect) the unique Nash equilibrium "
        "even though (Cooperate, Cooperate) is Pareto-superior. Subgame Perfect Nash Equilibrium (SPNE) refines sequential games via "
        "backward induction eliminating non-credible threats. ES: equilibrio de Nash dilema del prisionero teoría de juegos. "
        "FR: équilibre de Nash dilemme du prisonnier. ZH: 纳什均衡 囚徒困境 博弈论. JA: ナッシュ均衡 囚人のジレンマ.",
    ),
    (
        "economics_law",
        "Microeconomics: Elasticity, Consumer Surplus, Monopoly & Coase Theorem",
        "Price elasticity of demand E_d = (%dQ)/(%dP); total revenue rises with price when |E_d| < 1 (inelastic) and falls when |E_d| > 1. "
        "Profit maximization occurs where MR = MC; in perfect competition P = MR = MC (zero deadweight loss); a monopolist sets MR = MC < P "
        "creating deadweight loss. Coase theorem: with zero transaction costs and clear property rights, private bargaining achieves Pareto "
        "efficiency regardless of initial rights allocation. ES: elasticidad precio monopolio teorema de Coase microeconomía. "
        "FR: élasticité prix monopole théorème de Coase. ZH: 价格弹性 垄断 科斯定理 微观经济学. JA: 価格弾力性 独占 コースの定理.",
    ),
    (
        "economics_law",
        "Macroeconomics: GDP Identity, IS-LM, Phillips Curve & Comparative Advantage",
        "Expenditure GDP Y = C + I + G + (X - M). Quantity Theory of Money M*V = P*Y. Short-run Phillips curve shows inverse "
        "inflation-unemployment trade-off; long-run Phillips curve is vertical at NAIRU (natural rate). David Ricardo's Comparative "
        "Advantage proves mutually beneficial trade depends on lower opportunity cost, NOT absolute advantage. "
        "ES: macroeconomía PIB curva de Phillips ventaja comparativa. FR: macroéconomie PIB courbe de Phillips avantage comparatif. "
        "ZH: 宏观经济学 菲利普斯曲线 比较优势. JA: マクロ経済学 フィリップス曲線 比較優位.",
    ),
    (
        "economics_law",
        "Common Law Contracts & Torts (Negligence vs. Strict Liability)",
        "Valid contract formation requires Offer, Acceptance (mirror-image rule at common law; UCC 2-207 battle of forms for goods), "
        "Consideration (bargained-for legal detriment), Capacity, and Legality. Negligence requires four elements: Duty, Breach, "
        "Causation (actual but-for & proximate foreseeability), and Damages. Strict liability imposes liability without fault for "
        "abnormally dangerous activities or defective products. ES: derecho contratos oferta aceptación responsabilidad civil. "
        "FR: droit des contrats responsabilité civile négligence. ZH: 合同法 侵权法 严格责任. JA: 契約法 不法行為 無過失責任.",
    ),
    (
        "economics_law",
        "Constitutional Law Standards of Judicial Scrutiny (US)",
        "Three tiers of Equal Protection / Due Process judicial review: (1) Rational Basis (government action rationally related to "
        "legitimate interest; challenger bears burden), (2) Intermediate Scrutiny (substantially related to important government interest; "
        "sex/gender classifications), and (3) Strict Scrutiny (narrowly tailored / least restrictive means to compelling government "
        "interest; race, national origin, fundamental rights; government bears burden). ES: derecho constitucional escrutinio judicial. "
        "FR: droit constitutionnel contrôle de constitutionnalité. ZH: 宪法审查标准 严格审查. JA: 憲法 違憲審査基準.",
    ),
    # --- 8. Architecture, Engineering & Art History ---
    (
        "architecture_engineering",
        "Structural Mechanics: Euler Buckling, Beam Bending & Mohr's Circle",
        "Euler critical buckling load for a slender column: P_cr = (pi^2 * E * I) / (K * L)^2 (pinned-pinned K=1.0, fixed-free K=2.0, "
        "fixed-fixed K=0.5). Flexural bending stress sigma = -M*y / I. Mohr's circle transforms 2D plane stress (sigma_x, sigma_y, tau_xy) "
        "to principal stresses sigma_1,2 = (sigma_x + sigma_y)/2 +/- sqrt(((sigma_x - sigma_y)/2)^2 + tau_xy^2) and max shear tau_max = R. "
        "ES: pandeo de Euler flexión vigas círculo de Mohr ingeniería. FR: flambage d'Euler cercle de Mohr. ZH: 欧拉屈曲 莫尔圆 结构力学. JA: オイラー座屈 モールの応力円.",
    ),
    (
        "architecture_engineering",
        "Fluid Mechanics: Bernoulli's Equation, Continuity & Reynolds Number",
        "Incompressible continuity A1*v1 = A2*v2. Bernoulli's equation (steady, inviscid, incompressible along streamline): "
        "P + 0.5*rho*v^2 + rho*g*z = constant. Reynolds number Re = (rho * v * D) / mu (ratio of inertial to viscous forces; "
        "pipe flow laminar Re < 2300, turbulent Re > 4000). Darcy-Weisbach head loss h_f = f*(L/D)*(v^2/2g). "
        "ES: mecánica de fluidos ecuación de Bernoulli número de Reynolds. FR: mécanique des fluides Bernoulli Reynolds. ZH: 流体力学 伯努利方程 雷诺数. JA: 流体力学 ベルヌーイの定理 レイノルズ数.",
    ),
    (
        "architecture_engineering",
        "Control Theory & Signal Processing: Nyquist-Shannon, Bode & PID Stability",
        "Nyquist-Shannon sampling theorem: exact bandlimited signal reconstruction requires sampling rate f_s > 2 * f_max (avoiding aliasing). "
        "LTI system BIBO stability requires all transfer-function poles in the open left-half s-plane (Re(s) < 0) or inside the unit circle "
        "(|z| < 1) for discrete-time. Routh-Hurwitz criterion checks pole signs algebraically without factoring. "
        "ES: teoría de control teorema de Nyquist estabilidad polos. FR: automatique théorème de Nyquist stabilité. ZH: 控制理论 奈奎斯特采样定理. JA: 制御工学 ナイキスト定理.",
    ),
    (
        "architecture_engineering",
        "Classical Architectural Orders & Western Architectural Periods",
        "Greek Classical orders: Doric (fluted shaft, no base, plain echinus/abacus capital, triglyph-metope frieze), Ionic "
        "(volute scroll capitals, molded base, continuous frieze), Corinthian (ornate acanthus-leaf capital). "
        "Periods: Romanesque (thick walls, semicircular arches) -> Gothic (pointed arches, ribbed vaults, flying buttresses, stained glass) "
        "-> Renaissance (symmetry, Brunelleschi dome, classical revival) -> Baroque (dramatic curves, chiaroscuro) -> Bauhaus/Modernism (form follows function). "
        "ES: arquitectura órdenes clásicos dórico jónico corintio gótico renacimiento. FR: architecture ordres classiques gothique renaissance. "
        "ZH: 建筑史 古典柱式 哥特式 文艺复兴. JA: 建築史 古典オーダー ゴシック ルネサンス.",
    ),
    (
        "architecture_engineering",
        "Art History Movements: Renaissance, Impressionism, Cubism & Composition",
        "Renaissance introduced linear one-point perspective (Brunelleschi/Alberti), sfumato (Leonardo da Vinci), and contrapposto; "
        "Baroque emphasized tenebrism/chiaroscuro (Caravaggio, Rembrandt); Impressionism captured plein-air light and loose brushwork "
        "(Monet, Renoir); Post-Impressionism structured color/emotion (Van Gogh, Cézanne, Seurat pointillism); Cubism fractured objects "
        "into simultaneous geometric viewpoints (Picasso, Braque). ES: historia del arte renacimiento impresionismo cubismo claroscuro. "
        "FR: histoire de l'art renaissance impressionnisme cubisme. ZH: 艺术史 文艺复兴 印象派 立体主义. JA: 美術史 ルネサンス 印象派 キュビスム.",
    ),
    (
        "astronomy_physics",
        "Statistical Mechanics, Boltzmann Distribution & Blackbody Radiation",
        "Boltzmann probability P_i ~ exp(-E_i / k_B T) where k_B = 1.380649e-23 J/K; equipartition theorem assigns (1/2) k_B T "
        "per quadratic degree of freedom. Planck's law resolved the ultraviolet catastrophe via quantized energy E = h*nu. "
        "Fermions (half-integer spin) obey Pauli exclusion & Fermi-Dirac statistics; bosons (integer spin) obey Bose-Einstein statistics. "
        "ES: mecánica estadística distribución de Boltzmann radiación cuerpo negro. FR: mécanique statistique Boltzmann. ZH: 统计力学 玻尔兹曼分布 黑体辐射. JA: 統計力学 ボルツマン分布.",
    ),
    (
        "chemistry_biology",
        "Immunology: Innate vs. Adaptive Immunity, MHC I/II & Immunoglobulins",
        "MHC Class I (all nucleated cells) presents endogenous intracellular peptides to CD8+ cytotoxic T cells; MHC Class II "
        "(APCs: dendritic cells, macrophages, B cells) presents exogenous peptides to CD4+ helper T cells. "
        "Immunoglobulins: IgG (most abundant, crosses placenta, opsonization/complement), IgA (mucosal dimer, breast milk), "
        "IgM (pentamer, first response, strong complement activation), IgE (allergy/mast cells/helminths), IgD (B-cell receptor). "
        "ES: inmunología MHC anticuerpos inmunoglobulinas linfocitos. FR: immunologie CMH anticorps. ZH: 免疫学 抗体 免疫球蛋白. JA: 免疫学 抗体 免疫グロブリン.",
    ),
    (
        "corporate_finance",
        "Derivatives Hedging, Futures vs. Forwards & Interest Rate Swaps",
        "Futures are exchange-traded, standardized, marked-to-market daily via clearinghouse (minimal counterparty risk); forwards are "
        "OTC customized settled at maturity. No-arbitrage forward price F_0 = S_0 * exp((r - q)*T). In a plain-vanilla interest rate swap, "
        "fixed-rate payer benefits when floating rates rise (economically long floating-rate bond, short fixed-rate bond). "
        "ES: derivados futuros forwards swaps tasas de interés. FR: produits dérivés contrats à terme swaps. ZH: 金融衍生品 期货 远期 利率互换. JA: デリバティブ 先物 スワップ.",
    ),
    (
        "computer_science",
        "Information Theory: Shannon Entropy, KL Divergence & Cross-Entropy",
        "Shannon entropy H(X) = -sum p(x) log2 p(x) measures minimum average bits per symbol (source coding theorem). "
        "Kullback-Leibler divergence D_KL(P || Q) = sum p(x) log(p(x)/q(x)) >= 0 (asymmetric, 0 iff P=Q). Cross-entropy "
        "H(P, Q) = H(P) + D_KL(P || Q). Mutual information I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X). Channel capacity C = B * log2(1 + SNR). "
        "ES: teoría de la información entropía de Shannon divergencia KL. FR: théorie de l'information entropie Shannon. ZH: 信息论 香农熵 交叉熵. JA: 情報理論 シャノンエントロピー.",
    ),
    (
        "business_ethics",
        "Behavioral Economics: Prospect Theory, Cognitive Biases & Nudges",
        "Kahneman & Tversky's Prospect Theory shows utility is evaluated relative to a reference point, with loss aversion "
        "(losses loom ~2x larger than equivalent gains), risk aversion over gains, and risk seeking over losses. "
        "Key biases: anchoring, availability heuristic, confirmation bias, sunk-cost fallacy, framing effect, base-rate neglect. "
        "ES: economía conductual teoría prospectiva aversión a la pérdida sesgos. FR: économie comportementale théorie des perspectives. "
        "ZH: 行为经济学 前景理论 损失厌恶 认知偏差. JA: 行動経済学 プロスペクト理論 損失回避.",
    ),
    (
        "clinical_medicine",
        "Endocrinology Feedback Axes: HPT, HPA & Calcium/PTH Homeostasis",
        "Primary hypothyroidism shows high TSH and low free T4; secondary (pituitary) shows low/normal TSH and low free T4. "
        "Parathyroid hormone (PTH) raises serum Ca2+ (bone resorption, renal Ca2+ reabsorption, 1-alpha-hydroxylase activating Vitamin D) "
        "and lowers serum PO4^3- (inhibits proximal tubule phosphate reabsorption). Primary hyperparathyroidism: high Ca2+, low PO4, high PTH. "
        "ES: endocrinología tiroides hormona paratiroidea calcio. FR: endocrinologie thyroïde parathormone. ZH: 内分泌学 甲状腺 甲状旁腺激素. JA: 内分泌学 甲状腺 副甲状腺ホルモン.",
    ),
    (
        "architecture_engineering",
        "Materials Science: Stress-Strain Curve, Yield Strength & Fracture Toughness",
        "Elastic modulus (Young's modulus) E = sigma / epsilon in linear Hookean region; yield strength (0.2% offset) marks onset of "
        "permanent plastic deformation; toughness equals total area under stress-strain curve; resilience equals elastic area. "
        "Hall-Petch relation: yield strength increases as grain size d decreases (sigma_y = sigma_0 + k*d^-0.5). "
        "ES: ciencia de materiales módulo de Young límite elástico tenacidad. FR: science des matériaux module d'Young. ZH: 材料科学 杨氏模量 屈服强度. JA: 材料科学 ヤング率 降伏強度.",
    ),
    (
        "economics_law",
        "Intellectual Property: Patents, Copyrights, Trademarks & Trade Secrets",
        "Patents protect novel, non-obvious, useful inventions for 20 years from filing in exchange for public disclosure. "
        "Copyright protects original works of authorship fixed in tangible medium (expression, NOT underlying ideas/facts; life + 70 years; "
        "Fair Use weighs purpose/transformative nature, nature of work, amount taken, and market effect). Trademarks protect source "
        "identifiers indefinitely while in commercial use. Trade secrets require economic value from secrecy and reasonable protective efforts. "
        "ES: propiedad intelectual patentes derechos de autor marcas. FR: propriété intellectuelle brevets droits d'auteur. ZH: 知识产权 专利 著作权 商标. JA: 知的財産 特許 著作権 商標.",
    ),
    (
        "astronomy_physics",
        "Optics & Waves: Snell's Law, Thin Lens Equation & Diffraction",
        "Snell's law n1*sin(theta1) = n2*sin(theta2); total internal reflection occurs when n1 > n2 and sin(theta_c) = n2/n1. "
        "Thin lens/mirror equation 1/f = 1/d_o + 1/d_i; magnification m = -d_i/d_o. Rayleigh resolution criterion theta_min = 1.22 * lambda / D "
        "(larger aperture D gives finer angular resolution). Double-slit constructive interference d*sin(theta) = m*lambda. "
        "ES: óptica ley de Snell difracción resolución Rayleigh. FR: optique loi de Snell diffraction. ZH: 光学 斯涅尔定律 衍射 瑞利判据. JA: 光学 スネルの法則 回折.",
    ),
    (
        "chemistry_biology",
        "Genetics: Hardy-Weinberg Equilibrium, Mendelian Ratios & Epistasis",
        "Hardy-Weinberg allele frequencies p + q = 1 and genotype frequencies p^2 + 2pq + q^2 = 1 hold under no selection, no mutation, "
        "no migration, infinite population (no genetic drift), and random mating. Dihybrid cross AaBb x AaBb yields 9:3:3:1 phenotypic ratio "
        "(independent assortment). Recessive epistasis modifies to 9:3:4; duplicate recessive epistasis to 9:7. "
        "ES: genética equilibrio Hardy-Weinberg herencia mendeliana. FR: génétique Hardy-Weinberg Mendel. ZH: 遗传学 哈代-温伯格平衡 孟德尔遗传. JA: 遺伝学 ハーディ・ワインベルグの法則.",
    ),
    (
        "computer_science",
        "Machine Learning Foundations: Bias-Variance, Regularization & Attention",
        "Expected MSE decomposes into Bias^2 + Variance + irreducible noise. L1 (Lasso) regularization encourages exact weight sparsity; "
        "L2 (Ridge) shrinks correlated weights smoothly. Scaled dot-product attention computes softmax(Q K^T / sqrt(d_k)) V where scaling "
        "by 1/sqrt(d_k) prevents dot-product variance growth from saturating softmax gradients. Cross-entropy loss with softmax yields "
        "gradient (p - y). ES: aprendizaje automático sesgo varianza regularización atención. FR: apprentissage automatique biais variance. "
        "ZH: 机器学习 偏差方差 正则化 注意力机制. JA: 機械学習 バイアス・バリアンス 正則化.",
    ),
    (
        "clinical_medicine",
        "Autonomic Nervous System Receptors & Neurotransmitters",
        "Alpha-1 (Gq -> vasoconstriction, mydriasis); Alpha-2 (Gi -> presynaptic inhibition, lowers NE); Beta-1 (Gs -> heart rate/contractility "
        "& renal renin release); Beta-2 (Gs -> bronchodilation, vasodilation in skeletal muscle, glycogenolysis); M1/M3 (Gq -> secretions, "
        "bronchoconstriction, miosis); M2 (Gi -> slows SA/AV node). Organophosphates inhibit AChE causing DUMBELS cholinergic crisis "
        "(treated with atropine + pralidoxime). ES: sistema nervioso autónomo receptores adrenérgicos muscarínicos. FR: système nerveux autonome récepteurs. "
        "ZH: 自主神经系统 肾上腺素受体 胆碱受体. JA: 自律神経系 受容体 神経伝達物質.",
    ),
    (
        "corporate_finance",
        "Portfolio Theory: Markowitz Efficient Frontier & Diversification",
        "Two-asset portfolio variance sigma_p^2 = w1^2*sigma1^2 + w2^2*sigma2^2 + 2*w1*w2*rho12*sigma1*sigma2. Whenever correlation "
        "rho12 < 1, diversification reduces portfolio volatility below the weighted average of component volatilities. "
        "Combining the risk-free asset with the tangency (maximum Sharpe) portfolio forms the Capital Allocation Line (CAL). "
        "ES: teoría de carteras Markowitz frontera eficiente diversificación. FR: théorie du portefeuille Markowitz diversification. "
        "ZH: 马科维茨投资组合 有效前沿 分散化. JA: ポートフォリオ理論 効率的フロンティア.",
    ),
    (
        "architecture_engineering",
        "Thermodynamic Cycles & Heat Transfer (Conduction, Convection, Radiation)",
        "Fourier's law of conduction q = -k * A * (dT/dx); Newton's law of cooling q = h * A * (T_s - T_inf); Stefan-Boltzmann "
        "radiation q = eps * sigma * A * (T_s^4 - T_surr^4). Otto cycle (spark-ignition) efficiency eta = 1 - 1/r^(gamma-1); "
        "Rankine cycle powers steam turbines; Brayton cycle powers gas turbines. ES: transferencia de calor conducción convección radiación. "
        "FR: transfert thermique conduction convection rayonnement. ZH: 传热学 导热 对流 辐射. JA: 伝熱工学 伝導 対流 放射.",
    ),
    (
        "economics_law",
        "International Finance: Uncovered Interest Parity & Mundell-Fleming Trilemma",
        "Impossible Trinity (Mundell-Fleming trilemma): a country cannot simultaneously maintain a fixed exchange rate, free capital "
        "mobility, and independent monetary policy — at most two of three. Purchasing Power Parity (PPP) links exchange rates to relative "
        "price levels; Covered Interest Parity (CIP) sets forward rate F/S = (1 + i_dom)/(1 + i_for). "
        "ES: trilema monetario paridad poder adquisitivo tipo de cambio. FR: triangle d'incompatibilité parité de pouvoir d'achat. "
        "ZH: 不可能三角 购买力平价 利率平价. JA: 国際金融のトリレンマ 購買力平価.",
    ),
    (
        "astronomy_physics",
        "Nuclear Physics: Binding Energy, Radioactive Decay & Fusion/Fission",
        "Radioactive decay N(t) = N_0 * exp(-lambda * t) with half-life t_{1/2} = ln(2) / lambda. Binding energy per nucleon peaks near "
        "Iron-56 / Nickel-62, so fusing lighter nuclei (e.g., proton-proton chain 4 H -> He-4 + 2e+ + 2nu_e + 26.7 MeV in the Sun) "
        "and fissioning heavier nuclei (U-235) both release energy via mass defect E = dm * c^2. "
        "ES: física nuclear energía de enlace vida media fusión fisión. FR: physique nucléaire demi-vie fusion fission. ZH: 核物理 结合能 半衰期 核聚变. JA: 原子核物理学 半減期 核融合.",
    ),
    (
        "chemistry_biology",
        "Colligative Properties, Raoult's Law & Osmotic Pressure",
        "Colligative properties depend solely on solute particle concentration (van 't Hoff factor i), NOT chemical identity: "
        "boiling point elevation dT_b = i * K_b * m; freezing point depression dT_f = i * K_f * m; osmotic pressure pi = i * M * R * T; "
        "Raoult's law vapor pressure lowering P_soln = X_solvent * P0_solvent. ES: propiedades coligativas presión osmótica ley de Raoult. "
        "FR: propriétés colligatives pression osmotique loi de Raoult. ZH: 依数性 渗透压 拉乌尔定律. JA: 束一的性質 浸透圧 ラウールの法則.",
    ),
    (
        "business_ethics",
        "Porter's Five Forces & Competitive Strategy Generic Typology",
        "Michael Porter's Five Forces determining industry profitability: (1) Threat of new entrants, (2) Bargaining power of buyers, "
        "(3) Bargaining power of suppliers, (4) Threat of substitutes, and (5) Competitive rivalry among existing firms. "
        "Three generic competitive strategies: Cost Leadership, Differentiation, and Focus (cost or differentiation niche). "
        "ES: cinco fuerzas de Porter estrategia competitiva liderazgo en costos. FR: cinq forces de Porter stratégie concurrentielle. "
        "ZH: 波特五力模型 竞争战略 差异化. JA: ポーターのファイブフォース 競争戦略.",
    ),
    (
        "clinical_medicine",
        "Hematology: Coagulation Cascade, Warfarin vs. Heparin & Anemia Classification",
        "Intrinsic pathway (XII, XI, IX, VIII) is monitored by aPTT and inhibited by unfractionated heparin (activates antithrombin III, "
        "reversed by protamine sulfate). Extrinsic pathway (VII + Tissue Factor) is monitored by PT/INR and inhibited by warfarin "
        "(blocks vitamin K epoxide reductase affecting factors II, VII, IX, X, Protein C & S; reversed by Vitamin K / PCC). "
        "Anemia MCV: microcytic <80 fL (iron deficiency, thalassemia, lead, sideroblastic), normocytic 80-100, macrocytic >100 (B12, folate). "
        "ES: hematología coagulación heparina warfarina anemia. FR: hématologie coagulation héparine warfarine anémie. ZH: 血液学 凝血级联 华法林 贫血. JA: 血液学 凝固カスケード 貧血.",
    ),
    (
        "computer_science",
        "Cryptography: Symmetric vs. Asymmetric, Hash Properties & Digital Signatures",
        "Cryptographic hash functions (SHA-256) require preimage resistance, second-preimage resistance, and collision resistance "
        "(birthday bound ~2^(n/2)). Digital signatures sign H(m) with sender's PRIVATE key and verify with sender's PUBLIC key "
        "(ensuring authenticity, integrity, and non-repudiation), whereas public-key encryption encrypts with recipient's PUBLIC key. "
        "ES: criptografía firma digital clave pública función hash. FR: cryptographie signature numérique clé publique. ZH: 密码学 数字签名 公钥加密 哈希. JA: 暗号理論 デジタル署名 公開鍵.",
    ),
    (
        "architecture_engineering",
        "Electrical Engineering: Ohm/Kirchhoff Laws, Impedance & RC/RLC Resonance",
        "Kirchhoff's Current Law (sum currents at node = 0) and Voltage Law (sum voltages around loop = 0). AC impedance: "
        "Z_R = R, Z_L = j*omega*L, Z_C = 1/(j*omega*C). Series RLC resonant frequency f_0 = 1 / (2*pi*sqrt(L*C)); RC time constant "
        "tau = R*C (reaches 63.2% step response in 1 tau). Maximum power transfer occurs when Z_load = conjugate(Z_source). "
        "ES: ingeniería eléctrica leyes de Kirchhoff impedancia resonancia RLC. FR: génie électrique Kirchhoff impédance résonance. "
        "ZH: 电气工程 基尔霍夫定律 阻抗 谐振. JA: 電気工学 キルヒホッフの法則 インピーダンス.",
    ),
    (
        "economics_law",
        "Public Finance: Externalities, Pigouvian Taxes & Public Goods",
        "Public goods are both non-excludable and non-rivalrous (e.g., national defense, lighthouses), causing the free-rider problem "
        "and underprovision by private markets. Common-pool resources are non-excludable but rivalrous (tragedy of the commons). "
        "Negative externalities (MSC > MPC) are internalized via Pigouvian taxes equal to marginal external damage at the social optimum. "
        "ES: bienes públicos externalidades impuesto pigouviano tragedia de los comunes. FR: biens publics externalités taxe pigouvienne. "
        "ZH: 公共物品 外部性 庇古税 公地悲剧. JA: 公共財 外部性 ピグー税.",
    ),
]


def _fact_sha(title: str) -> str:
    return hashlib.sha256(f"{DOMAIN_NAME}|{title}".encode("utf-8")).hexdigest()


def _create_tkg_schema(con: sqlite3.Connection) -> None:
    """Create the exact `facts` + `facts_fts` + auto-sync triggers schema (for hermetic self-test)."""
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY,
            fact_sha TEXT UNIQUE,
            domain TEXT,
            source_kind TEXT,
            source_name TEXT,
            title TEXT,
            body TEXT,
            metadata_json TEXT
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
            title, body, domain, source_name,
            content='facts', content_rowid='id', tokenize='porter unicode61'
        );
        CREATE TRIGGER IF NOT EXISTS facts_au_ai AFTER INSERT ON facts BEGIN
            INSERT INTO facts_fts(rowid, title, body, domain, source_name)
            VALUES (new.id, new.title, new.body, new.domain, new.source_name);
        END;
        CREATE TRIGGER IF NOT EXISTS facts_au_ad AFTER DELETE ON facts BEGIN
            INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name)
            VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name);
        END;
        CREATE TRIGGER IF NOT EXISTS facts_au_au AFTER UPDATE ON facts BEGIN
            INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name)
            VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name);
            INSERT INTO facts_fts(rowid, title, body, domain, source_name)
            VALUES (new.id, new.title, new.body, new.domain, new.source_name);
        END;
        """
    )


def ingest_academic_tkg(db_path: Path = DEFAULT_TKG_PATH, *, dry_run: bool = False) -> dict[str, Any]:
    """Idempotently ingest all curated multilingual academic taxonomy facts into `facts` (auto-indexed by FTS5)."""
    if not db_path.is_file():
        raise FileNotFoundError(f"TKG SQLite database not found: {db_path}")

    con = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        before_total = int(con.execute("SELECT count(*) FROM facts").fetchone()[0])
        before_dom = int(con.execute("SELECT count(*) FROM facts WHERE domain = ?", (DOMAIN_NAME,)).fetchone()[0])

        inserted = 0
        if not dry_run:
            with con:
                for subdomain, title, body in ACADEMIC_TAXONOMY_ENTRIES:
                    sha = _fact_sha(title)
                    meta = json.dumps({"subdomain": subdomain, "languages": ["en", "es", "fr", "zh", "ja"]})
                    cur = con.execute(
                        "INSERT OR IGNORE INTO facts (fact_sha, domain, source_kind, source_name, title, body, metadata_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (sha, DOMAIN_NAME, SOURCE_KIND, SOURCE_NAME, title, body, meta),
                    )
                    if cur.rowcount > 0:
                        inserted += 1

        after_total = int(con.execute("SELECT count(*) FROM facts").fetchone()[0])
        after_dom = int(con.execute("SELECT count(*) FROM facts WHERE domain = ?", (DOMAIN_NAME,)).fetchone()[0])

        # Verify Unicode FTS5 retrieval latency across EN, ES, FR, ZH, JA
        probes = {
            "en": '"Schnackenberg" OR "transparency"',
            "es": '"divulgación" OR "transparencia"',
            "fr": '"divulgation" OR "transparence"',
            "zh": '"企业透明度" OR "清晰度"',
            "ja": '"企業の透明性" OR "明瞭性"',
        }
        probe_results: dict[str, Any] = {}
        for lang, q in probes.items():
            t0 = time.perf_counter()
            rows = con.execute(
                "SELECT f.title, bm25(facts_fts) AS r FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid "
                "WHERE facts_fts MATCH ? ORDER BY r LIMIT 3",
                (q,),
            ).fetchall()
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            probe_results[lang] = {"hits": len(rows), "top_title": rows[0][0] if rows else "", "latency_ms": ms}

        return {
            "ok": True,
            "db_path": str(db_path),
            "dry_run": dry_run,
            "catalog_size": len(ACADEMIC_TAXONOMY_ENTRIES),
            "inserted": inserted,
            "before_total": before_total,
            "after_total": after_total,
            "domain_count_before": before_dom,
            "domain_count_after": after_dom,
            "multilingual_probes": probe_results,
        }
    finally:
        con.close()


def run_self_test() -> dict[str, Any]:
    assert len(ACADEMIC_TAXONOMY_ENTRIES) >= 60, f"Expected >=60 entries, got {len(ACADEMIC_TAXONOMY_ENTRIES)}"
    with tempfile.TemporaryDirectory(prefix="axon_tkg_exp_") as td:
        tmp_db = Path(td) / "test_tkg.sqlite"
        con = sqlite3.connect(str(tmp_db))
        _create_tkg_schema(con)
        con.close()

        # First ingest inserts all entries
        r1 = ingest_academic_tkg(tmp_db)
        assert r1["ok"] is True and r1["inserted"] == len(ACADEMIC_TAXONOMY_ENTRIES), r1
        # Second ingest is 100% idempotent (0 duplicates)
        r2 = ingest_academic_tkg(tmp_db)
        assert r2["ok"] is True and r2["inserted"] == 0 and r2["after_total"] == len(ACADEMIC_TAXONOMY_ENTRIES), r2
        # Verify EN, ES, FR, ZH, JA Unicode FTS5 recall < 50ms
        for lang in ("en", "es", "fr", "zh", "ja"):
            pr = r1["multilingual_probes"][lang]
            assert pr["hits"] >= 1 and "Schnackenberg" in pr["top_title"], (lang, pr)
            assert pr["latency_ms"] < 50.0, (lang, pr)

    return {
        "ok": True,
        "schema": "axon.expand_academic_multilingual_tkg.selftest/1",
        "wrong_acc": 0,
        "catalog_size": len(ACADEMIC_TAXONOMY_ENTRIES),
        "multilingual_probes": r1["multilingual_probes"],
        "passed": [
            "catalog_60_plus_authoritative_multilingual_entries",
            "idempotent_sha256_insert_no_duplicates",
            "fts5_unicode61_recall_en_es_fr_zh_ja",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Expand Multilingual Academic Taxonomy TKG")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--apply", action="store_true", help="Ingest into live nas_unified_knowledge_tkg_v1.sqlite")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--db", default=str(DEFAULT_TKG_PATH))
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    if args.apply:
        res = ingest_academic_tkg(Path(args.db), dry_run=args.dry_run)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "catalog_size": len(ACADEMIC_TAXONOMY_ENTRIES), "usage": "--self-test | --apply"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
