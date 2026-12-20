"""Candidate linguistic features per dataset (feature spec v0).

Each list is ordered by a-priori priority: during label-free selection
(scripts/select_features.py), when two candidates are highly correlated the earlier one
is kept, and the list is truncated to the feature budget in this order.

`expected` records the expected direction of the feature's effect, written before any
model was trained (RQ1 linguistic-alignment reference). Keys are class names from
data/labels/label_maps.json; "+" means a larger value should raise that class's
probability, "-" lower it. An empty dict means no a-priori expectation.
These are proposals and should be reviewed by the team (docs/PHASE_A.md §8.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Feature:
    name: str
    group: str  # lexical | syntactic | surface | discourse | task
    source: str  # "lftk:<key>" or "custom"
    description: str
    expected: dict[str, str] = field(default_factory=dict)


ADV = {"adv": "+", "ele": "-"}
ADV_NEG = {"adv": "-", "ele": "+"}
HATE = {"hatespeech": "+"}

# --- Shared building blocks ----------------------------------------------------------
def _common(expect_adv: bool) -> dict[str, Feature]:
    e = (lambda d: d) if expect_adv else (lambda d: {})
    return {f.name: f for f in [
        Feature("mean_sentence_length", "surface", "lftk:a_word_ps", "평균 문장 길이 (단어 수)", e(ADV)),
        Feature("mean_dep_length", "syntactic", "custom", "토큰과 head 사이 거리의 평균 (구문 복잡도)", e(ADV)),
        Feature("rare_word_ratio", "lexical", "custom", "wordfreq Zipf < 3.0인 알파벳 단어 비율", e(ADV)),
        Feature("mean_word_aoa", "lexical", "lftk:a_kup_pw", "단어 평균 습득 연령 (Kuperman AoA)", e(ADV)),
        Feature("mean_word_frequency", "lexical", "lftk:a_subtlex_us_zipf_pw", "단어 평균 빈도 (SUBTLEX-US Zipf)", e(ADV_NEG)),
        Feature("syllables_per_word", "surface", "lftk:a_syll_pw", "단어당 평균 음절 수", e(ADV)),
        Feature("polysyllabic_ratio", "surface", "lftk:t_syll2/t_word", "3음절 이상 단어 비율", e(ADV)),
        Feature("chars_per_word", "surface", "lftk:a_char_pw", "단어당 평균 글자 수", e(ADV)),
        Feature("mean_tree_depth", "syntactic", "custom", "문장별 dependency tree 최대 깊이의 평균", e(ADV)),
        Feature("subclause_ratio", "syntactic", "custom", "종속절 관계(advcl, ccomp, xcomp, acl, relcl, csubj) 비율 (단어당)", e(ADV)),
        Feature("passive_ratio", "syntactic", "custom", "수동태 표지(nsubjpass, auxpass) 수 / 동사 수", e(ADV)),
        Feature("lexical_diversity", "lexical", "lftk:root_ttr", "Root type-token ratio (Guiraud)", e(ADV)),
        Feature("text_length", "surface", "lftk:t_word", "텍스트 길이 (단어 수)", e(ADV)),
        Feature("noun_ratio", "syntactic", "lftk:a_noun_pw", "명사 비율", e(ADV)),
        Feature("verb_ratio", "syntactic", "lftk:a_verb_pw", "동사 비율"),
        Feature("adj_ratio", "syntactic", "lftk:a_adj_pw", "형용사 비율", e(ADV)),
        Feature("adv_ratio", "syntactic", "lftk:a_adv_pw", "부사 비율"),
        Feature("pron_ratio", "syntactic", "lftk:a_pron_pw", "대명사 비율", e(ADV_NEG)),
        Feature("adp_ratio", "syntactic", "lftk:a_adp_pw", "전치사 비율", e(ADV)),
        Feature("sconj_ratio", "syntactic", "lftk:a_sconj_pw", "종속 접속사 비율", e(ADV)),
        Feature("cconj_ratio", "syntactic", "lftk:a_cconj_pw", "등위 접속사 비율"),
        Feature("propn_ratio", "syntactic", "lftk:a_propn_pw", "고유명사 비율"),
        Feature("aux_ratio", "syntactic", "lftk:a_aux_pw", "조동사 비율"),
        Feature("num_ratio", "syntactic", "lftk:a_num_pw", "수사 비율"),
        Feature("entity_ratio", "discourse", "lftk:a_n_ent_pw", "개체명 비율"),
        Feature("stopword_ratio", "lexical", "lftk:a_stopword_pw", "불용어 비율", e(ADV_NEG)),
        Feature("negation_ratio", "syntactic", "custom", "부정 표현(neg 관계, not/no/never 등) 비율"),
    ]}


ONESTOP = list(_common(expect_adv=True).values())

_c = _common(expect_adv=False)
HATEXPLAIN = [
    Feature("hurtlex_ethnic_slur", "task", "custom", "HurtLex PS(인종 비하·고정관념) 어휘 비율", HATE),
    Feature("hurtlex_derogatory", "task", "custom", "HurtLex CDS(비하어) 어휘 비율", HATE),
    Feature("hurtlex_moral_defect", "task", "custom", "HurtLex DMC(도덕적 결함) 어휘 비율", HATE),
    Feature("hurtlex_disability", "task", "custom", "HurtLex DDP·DDF(장애 비하) 어휘 비율", HATE),
    Feature("hurtlex_animal", "task", "custom", "HurtLex AN(동물 비유) 어휘 비율", HATE),
    Feature("hurtlex_sexual", "task", "custom", "HurtLex ASM·ASF·PR(성적 비하) 어휘 비율", {"offensive": "+"}),
    Feature("hurtlex_homophobic", "task", "custom", "HurtLex OM(동성애 관련 비하) 어휘 비율", HATE),
    Feature("hurtlex_crime", "task", "custom", "HurtLex RE(범죄·부도덕) 어휘 비율", HATE),
    Feature("identity_gender", "task", "custom", "성별 집단 언급 비율", HATE),
    Feature("identity_sexuality_gender_identity", "task", "custom", "성적 지향·성별 정체성 집단 언급 비율", HATE),
    Feature("identity_race_ethnicity", "task", "custom", "인종·민족 집단 언급 비율", HATE),
    Feature("identity_religion", "task", "custom", "종교 집단 언급 비율", HATE),
    Feature("identity_migration", "task", "custom", "이민·난민 집단 언급 비율", HATE),
    Feature("identity_disability", "task", "custom", "장애 집단 언급 비율", HATE),
    Feature("third_plural_ratio", "discourse", "custom", "3인칭 복수 대명사(they/them/their) 비율 — 타자화", HATE),
    Feature("first_plural_ratio", "discourse", "custom", "1인칭 복수 대명사(we/us/our) 비율 — 내집단", HATE),
    Feature("second_person_ratio", "discourse", "custom", "2인칭 대명사(you/your/u/ur) 비율 — 직접 공격", {"offensive": "+"}),
    Feature("first_singular_ratio", "discourse", "custom", "1인칭 단수 대명사(i/me/my/im) 비율"),
    _c["negation_ratio"],
    Feature("user_mention_ratio", "discourse", "custom", "<user> placeholder 비율"),
    Feature("emoji_ratio", "surface", "custom", "Emoji 비율"),
    _c["text_length"], _c["rare_word_ratio"], _c["mean_word_frequency"], _c["chars_per_word"],
    _c["mean_dep_length"], _c["adj_ratio"], _c["noun_ratio"], _c["verb_ratio"], _c["propn_ratio"],
    _c["adv_ratio"], _c["lexical_diversity"],
]

_UNFAIR_CATS = [
    "limitation_of_liability", "unilateral_termination", "unilateral_change", "content_removal",
    "contract_by_using", "choice_of_law", "jurisdiction", "arbitration",
]
_PROVIDER_POWER = {"unilateral_termination": "+", "unilateral_change": "+", "content_removal": "+"}
UNFAIR_TOS = [
    *[Feature(f"kw_{c}", "task", "custom", f"'{c}' 유형 키워드 비율 (configs/phase_a/lexicons/unfair_tos.yaml)", {c: "+"})
      for c in _UNFAIR_CATS],
    Feature("kw_discretion", "task", "custom", "재량 표현(sole discretion, at any time, without notice 등) 비율", _PROVIDER_POWER),
    Feature("kw_conditional", "task", "custom", "조건 표현(if, unless, provided that) 비율"),
    Feature("provider_pronoun_ratio", "discourse", "custom", "사업자 지칭 대명사(we/us/our) 비율", _PROVIDER_POWER),
    Feature("user_pronoun_ratio", "discourse", "custom", "이용자 지칭 대명사(you/your) 비율"),
    Feature("modal_may_ratio", "syntactic", "custom", "허가·재량 조동사 may 비율", _PROVIDER_POWER),
    Feature("modal_obligation_ratio", "syntactic", "custom", "의무 조동사 shall/must 비율"),
    replace(_c["negation_ratio"], expected={"limitation_of_liability": "+"}),  # "not liable", "no warranty"
    _c["passive_ratio"],
    _c["text_length"], _c["mean_dep_length"], _c["rare_word_ratio"], _c["mean_word_frequency"],
    _c["chars_per_word"], _c["subclause_ratio"], _c["noun_ratio"], _c["verb_ratio"], _c["adj_ratio"],
    _c["adv_ratio"], _c["propn_ratio"], _c["entity_ratio"], _c["num_ratio"],
]

CANDIDATES: dict[str, list[Feature]] = {
    "onestop": ONESTOP,
    "hatexplain": HATEXPLAIN,
    "unfair_tos": UNFAIR_TOS,
}
# HateCheck is evaluated with the HateXplain feature set.
CANDIDATES["hatecheck"] = HATEXPLAIN

for _name, _feats in CANDIDATES.items():
    _names = [f.name for f in _feats]
    assert len(_names) == len(set(_names)), f"duplicate candidate in {_name}"
