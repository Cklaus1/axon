"""``cere/semantics`` - a language-independent semantic IR.

:class:`SemanticNormalizer` maps natural language (English, Spanish, French, German,
Chinese) *and* executable code (Python expressions / functions / comprehensions via ``ast``
and SQL-style queries) onto one :class:`SemanticFrame`: an intent, actors, entities, typed
relations and numeric / comparison constraints. Frames built from equivalent sources share
the same ``canonical_digest``.

Everything here is deterministic and rule-based (a multilingual lexicon plus longest-match
phrase segmentation); no model or network is involved, so frames are ``static_clue`` evidence
unless a caller attaches stronger evidence when exporting.

Also provided: :class:`CoreferenceResolver`, :class:`AmbiguityDetector`,
:func:`score_semantic_equivalence` and :func:`export_semantic_asset`.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .spine import (
    CausalEvidenceStatus,
    PortabilityTier,
    PortableIntelligenceAsset,
    build_asset,
    canonical_json,
    now_et_iso,
    sha256_hex,
)

INTENTS: tuple[str, ...] = (
    "filter", "sort", "aggregate", "create", "update", "delete",
    "transfer", "verify", "compute", "query", "restrict",
)
_GENERIC_INTENTS = frozenset({"query", "compute"})
LANGUAGES: tuple[str, ...] = ("en", "es", "fr", "de", "zh")
AMBIGUITY_KINDS: tuple[str, ...] = ("lexical", "vague", "scope", "referential")


def _fold(text: str) -> str:
    """Lower-case and strip accents (``âge`` -> ``age``, ``Größe`` -> ``grosse``)."""
    text = unicodedata.normalize("NFKC", text).lower().replace("ß", "ss")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


# ---------------------------------------------------------------------------
# Multilingual lexicon
# ---------------------------------------------------------------------------

_LEX: dict[str, tuple[str, str]] = {}
_KEY_LANGS: dict[str, set[str]] = {}
_PLURAL: set[str] = set()


def _r(kind: str, value: str, *, plural: bool = False, **langs: str) -> None:
    """Register surface forms. Each ``lang="a|b|c"`` argument lists that language's forms."""
    for lang, forms in langs.items():
        for form in forms.split("|"):
            key = " ".join(_fold(form).split())
            if not key:
                continue
            prior = _LEX.get(key)
            if prior is not None and prior != (kind, value):
                raise RuntimeError(f"lexicon conflict for {key!r}: {prior} vs {(kind, value)}")
            _LEX[key] = (kind, value)
            _KEY_LANGS.setdefault(key, set()).add(lang)
            if plural:
                _PLURAL.add(key)


# entities ------------------------------------------------------------------
def _ent(canon: str, sing: dict[str, str], plur: dict[str, str] | None = None) -> None:
    _r("entity", canon, **sing)
    if plur:
        _r("entity", canon, plural=True, **plur)


_ent("user", dict(en="user", es="usuario", fr="utilisateur", de="benutzer|nutzer", zh="用户"),
     dict(en="users", es="usuarios", fr="utilisateurs", de="benutzern|nutzern"))
_ent("customer", dict(en="customer", es="cliente", fr="client", de="kunde", zh="客户"),
     dict(en="customers", es="clientes", fr="clients", de="kunden"))
_ent("product", dict(en="product", es="producto", fr="produit", de="produkt", zh="产品|商品"),
     dict(en="products", es="productos", fr="produits", de="produkte|produkten"))
_ent("order", dict(en="order", es="pedido", fr="commande", de="bestellung", zh="订单"),
     dict(en="orders", es="pedidos", fr="commandes", de="bestellungen"))
_ent("account", dict(en="account", es="cuenta", fr="compte", de="konto", zh="账户|账号"),
     dict(en="accounts", es="cuentas", fr="comptes", de="konten"))
_ent("employee", dict(en="employee", es="empleado", fr="employé", de="mitarbeiter", zh="员工"),
     dict(en="employees", es="empleados", fr="employés"))
_ent("server", dict(en="server", es="servidor", fr="serveur", zh="服务器"),
     dict(en="servers", es="servidores", fr="serveurs"))
_ent("file", dict(en="file", es="archivo", fr="fichier", de="datei", zh="文件"),
     dict(en="files", es="archivos", fr="fichiers", de="dateien"))
_ent("record", dict(en="record", es="registro", fr="enregistrement", de="datensatz", zh="记录"),
     dict(en="records", es="registros", fr="enregistrements", de="datensätze"))
_ent("request", dict(en="request", es="solicitud", fr="requête", de="anfrage", zh="请求"),
     dict(en="requests", es="solicitudes", fr="requêtes", de="anfragen"))
_ent("transaction", dict(en="transaction", es="transacción", fr="transaction", de="transaktion", zh="交易"),
     dict(en="transactions", es="transacciones", fr="transactions", de="transaktionen"))
_ent("database", dict(en="database", es="base de datos", fr="base de données", de="datenbank", zh="数据库"),
     dict(en="databases", es="bases de datos", fr="bases de données", de="datenbanken"))
_ent("task", dict(en="task", es="tarea", fr="tâche", de="aufgabe", zh="任务"),
     dict(en="tasks", es="tareas", fr="tâches", de="aufgaben"))
_ent("report", dict(en="report", es="informe", fr="rapport", de="bericht", zh="报告"),
     dict(en="reports", es="informes", fr="rapports", de="berichte"))
_r("unit", "money", en="dollar|dollars|usd|euro|euros", es="dólar|dólares|euros", fr="dollar|dollars",
   de="dollar|euro", zh="美元|欧元")

# attributes ----------------------------------------------------------------
_r("attr", "age", en="age", es="edad", fr="âge", de="alter", zh="年龄")
_r("attr", "price", en="price", es="precio", fr="prix", de="preis", zh="价格")
_r("attr", "latency", en="latency", es="latencia", fr="latence", de="latenz", zh="延迟")
_r("attr", "balance", en="balance", es="saldo", fr="solde", de="kontostand", zh="余额")
_r("attr", "salary", en="salary", es="salario", fr="salaire", de="gehalt", zh="工资")
_r("attr", "quantity", en="quantity", es="cantidad", fr="quantité", de="menge", zh="数量")
_r("attr", "score", en="score", es="puntuación", fr="score", de="punktzahl", zh="分数")
_r("attr", "name", en="name", es="nombre", de="name", zh="名字|名称")
_r("attr", "size", en="size", es="tamaño", fr="taille", de="größe", zh="大小")
_r("attr", "status", en="status", es="estado", fr="statut", de="status", zh="状态")
_r("attr", "amount", en="amount", es="monto", fr="montant", de="betrag", zh="金额")
_r("attr_op", "age|>", en="older than")
_r("attr_op", "age|<", en="younger than")
_r("attr_op", "price|<", en="cheaper than")
_r("attr_op", "price|>", en="more expensive than|pricier than")

# comparison operators --------------------------------------------------------
_r("op", ">=", en="at least|no less than|greater than or equal to|greater or equal to|more than or equal to|>=|≥",
   es="al menos|como mínimo|mayor o igual que|mayor o igual a",
   fr="au moins|supérieur ou égal à|supérieure ou égale à|supérieur ou égal",
   de="mindestens|größer oder gleich", zh="至少|大于等于|不少于|不低于")
_r("op", "<=", en="at most|no more than|less than or equal to|<=|≤",
   es="como máximo|menor o igual que|menor o igual a|a lo sumo",
   fr="au plus|inférieur ou égal à|inférieure ou égale à|inférieur ou égal",
   de="höchstens|kleiner oder gleich", zh="至多|小于等于|不超过|不多于|不高于")
_r("op", ">", en="greater than|more than|over|above|exceeds|>",
   es="mayor que|más de|superior a", fr="supérieur à|supérieure à|plus de|plus que",
   de="größer als|mehr als|über", zh="大于|超过|高于|多于")
_r("op", "<", en="less than|fewer than|under|below|<",
   es="menor que|menos de|inferior a", fr="inférieur à|inférieure à|moins de|moins que",
   de="kleiner als|weniger als|unter", zh="小于|低于|少于")
_r("op", "==", en="equal to|equals|exactly|==|=", es="igual a|exactamente", fr="égal à|égale à|exactement",
   de="gleich|genau", zh="等于")
_r("op", "!=", en="not equal to|!=|<>", es="diferente de|distinto de", fr="différent de", de="ungleich", zh="不等于")

# intents ---------------------------------------------------------------------
_r("intent", "query",
   en="find|search|select|list|show|get|retrieve|fetch|display",
   es="busca|buscar|encuentra|encontrar|muestra|mostrar|lista|listar|obtén|obtener",
   fr="trouve|trouver|cherche|chercher|affiche|afficher|liste|lister|montre|obtenir|récupère",
   de="finde|finden|suche|suchen|zeige|zeigen|anzeigen|auflisten|hole|abrufen",
   zh="查找|查询|搜索|找出|显示|列出|获取")
_r("intent", "filter", en="filter|keep only", es="filtra|filtrar", fr="filtre|filtrer", de="filtere|filtern", zh="筛选|过滤")
_r("intent", "sort", en="sort|rank", es="ordena|ordenar|clasifica", fr="trie|trier|ordonne|ordonner",
   de="sortiere|sortieren|ordne|ordnen", zh="排序|排列")
_r("intent", "aggregate:count", en="count", es="contar", fr="compter", de="zähle|zählen", zh="计数|统计")
_r("intent", "aggregate:sum", en="sum|summarize", es="suma|sumar", fr="somme|additionne", de="summiere|summieren", zh="求和|合计|汇总")
_r("intent", "aggregate:avg", en="average|avg|mean",
   es="promedio", fr="moyenne|moyen", de="durchschnitt|durchschnittlichen|durchschnittliche|mittelwert", zh="平均")
_r("intent", "aggregate:max", en="maximum", es="máximo", fr="maximum", de="maximum", zh="最大")
_r("intent", "aggregate:min", en="minimum", es="mínimo", fr="minimum", de="minimum", zh="最小")
_r("intent", "create", en="create|add|insert|build",
   es="crea|crear|añade|agregar|inserta|insertar", fr="crée|créer|ajoute|ajouter|insère",
   de="erstelle|erstellen|erzeuge|erzeugen|anlegen|füge|hinzufügen", zh="创建|新建|添加|插入")
_r("intent", "update", en="update|modify|edit|change", es="actualiza|actualizar|modifica|modificar|cambia|cambiar",
   fr="actualise|actualiser|modifie|modifier|change|changer", de="aktualisiere|aktualisieren|ändere|ändern|modifiziere|bearbeite",
   zh="更新|修改|变更")
_r("intent", "delete", en="delete|remove|drop|erase", es="elimina|eliminar|borra|borrar|quita",
   fr="supprime|supprimer|efface|effacer|retire", de="lösche|löschen|entferne|entfernen", zh="删除|移除")
_r("intent", "transfer", en="transfer|transfers|send|sends|pay|pays|wire|wires",
   es="transfiere|transferir|envía|enviar|paga|pagar", fr="transfère|transférer|envoie|envoyer|paie|payer|vire",
   de="überweise|überweist|überweisen|übertrage|übertragen|sende|senden|bezahle", zh="转账|转移|汇款|支付")
_r("intent", "verify", en="verify|check|validate|confirm|ensure|assert", es="verifica|verificar|comprueba|comprobar|valida|validar|confirma",
   fr="vérifie|vérifier|valide|valider|confirme|contrôle", de="prüfe|prüfen|überprüfe|überprüfen|verifiziere|validiere|bestätige",
   zh="验证|检查|校验|确认")
_r("intent", "compute", en="compute|calculate|evaluate", es="calcula|calcular|computa", fr="calcule|calculer|évalue",
   de="berechne|berechnen|rechne", zh="计算|运算")
_r("intent", "restrict", en="restrict|limit|cap|forbid|prevent",
   es="limita|limitar|restringe|restringir|prohíbe", fr="limite|limiter|restreins|restreindre|interdit",
   de="beschränke|beschränken|begrenze|begrenzen|verbiete|untersage", zh="限制|禁止|约束")
_r("dir", "desc", en="descending|desc", es="descendente", fr="descendant|décroissant", de="absteigend", zh="降序")
_r("dir", "asc", en="ascending|asc", es="ascendente", fr="ascendant|croissant", de="aufsteigend", zh="升序")

# pronouns / demonstratives ---------------------------------------------------------
_r("pron", "it", en="it|its", zh="它")
_r("pron", "they", en="they|them|their|theirs", es="ellos|ellas", fr="ils|elles", zh="它们|他们|她们")
_r("pron", "he_she", en="he|she|him|her|his|hers", es="ella", fr="elle", de="er", zh="他|她")
_r("dem", "this", en="this|that")
_r("dem", "these", en="these|those")

_NUM_RE = re.compile(r"^\d+(?:,\d{3})*(?:\.\d+)?$")
_LAT_MAX = max(key.count(" ") + 1 for key in _LEX if not re.search(r"[\u4e00-\u9fff]", key))
_ZH_MAX = max(len(key) for key in _LEX if re.search(r"[\u4e00-\u9fff]", key))
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_MARKERS: dict[str, frozenset[str]] = {
    "en": frozenset("the all whose is are at least than of to from with and that who by for each every it they them their".split()),
    "es": frozenset("el los las la cuya cuyo es al menos de que con y por para todos todas un una del su sus".split()),
    "fr": frozenset("le les la dont est au moins de des que avec et par pour tous toutes un une du son ses l d qui".split()),
    "de": frozenset("der die das alle deren ist mindestens von mit und nach fur den dem ein eine einen an liegt aller dass".split()),
}
_FUNCTION_WORDS = frozenset().union(*_MARKERS.values()) | frozenset(
    "please can could would should will when if then what which whose how why i you we on in a an or not no "
    "el ella ellos si cada tout toute chaque jeder jede jedes wenn dann ob sie wir ihr es und oder ni ne pas "
    "se lo sus mi tu".split()
)
_GERMAN_DETERMINERS = frozenset("der die das den dem des ein eine einen einem einer eines alle aller allen jeder jede jedes "
                                "diese dieser dieses diesen kein keine keinen".split())
_DEFINITE_DETS = frozenset("the this that these those el la los las le les der die das den dem 这 该 此".split())
_SUBJECT_PRONOUN_FOLLOWERS = frozenset("is was are were has had have will would can could should must does did".split())


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class SemanticRelation:
    subject: str
    predicate: str
    object: str

    def to_list(self) -> list[str]:
        return [self.subject, self.predicate, self.object]


@dataclass(frozen=True)
class SemanticConstraint:
    attribute: str
    operator: str
    value: float | str

    def sort_key(self) -> tuple[str, str, str]:
        return (self.attribute, self.operator, repr(self.value))

    def to_list(self) -> list[Any]:
        return [self.attribute, self.operator, self.value]


@dataclass(frozen=True)
class SemanticAmbiguity:
    kind: str  # lexical | vague | scope | referential
    text: str
    detail: str = ""
    candidates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in AMBIGUITY_KINDS:
            raise ValueError(f"unknown ambiguity kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "text": self.text, "detail": self.detail, "candidates": list(self.candidates)}


def _digest_of(intent: str, actors: Sequence[str], entities: Sequence[str],
               relations: Sequence[SemanticRelation], constraints: Sequence[SemanticConstraint]) -> str:
    body = {
        "intent": intent,
        "actors": list(actors),
        "entities": list(entities),
        "relations": [r.to_list() for r in relations],
        "constraints": [c.to_list() for c in constraints],
    }
    return sha256_hex(canonical_json(body))


@dataclass(frozen=True)
class SemanticFrame:
    """Language-independent IR. ``canonical_digest`` ignores language and ambiguities."""

    intent: str
    actors: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    relations: tuple[SemanticRelation, ...] = ()
    constraints: tuple[SemanticConstraint, ...] = ()
    ambiguities: tuple[SemanticAmbiguity, ...] = ()
    source_language: str = "en"
    canonical_digest: str = ""

    def __post_init__(self) -> None:
        if self.intent not in INTENTS:
            raise ValueError(f"unknown intent {self.intent!r}")
        object.__setattr__(self, "actors", tuple(sorted(set(self.actors))))
        object.__setattr__(self, "entities", tuple(sorted(set(self.entities))))
        object.__setattr__(self, "relations", tuple(sorted(set(self.relations))))
        object.__setattr__(
            self, "constraints", tuple(sorted(set(self.constraints), key=SemanticConstraint.sort_key))
        )
        digest = _digest_of(self.intent, self.actors, self.entities, self.relations, self.constraints)
        if self.canonical_digest and self.canonical_digest != digest:
            raise ValueError("canonical_digest does not match frame content")
        object.__setattr__(self, "canonical_digest", digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "actors": list(self.actors),
            "entities": list(self.entities),
            "relations": [r.to_list() for r in self.relations],
            "constraints": [c.to_list() for c in self.constraints],
            "ambiguities": [a.to_dict() for a in self.ambiguities],
            "source_language": self.source_language,
            "canonical_digest": self.canonical_digest,
        }


# ---------------------------------------------------------------------------
# Tokenisation / lexicon classification
# ---------------------------------------------------------------------------

_LATIN_TOKEN_RE = re.compile(r"(>=|<=|==|!=|<>|≥|≤|[<>=]|\d+(?:,\d{3})*(?:\.\d+)?|[^\W\d_]+)")
_ZH_TOKEN_RE = re.compile(r"(>=|<=|==|!=|<>|≥|≤|[<>=]|\d+(?:\.\d+)?|[A-Za-z]+|[\u4e00-\u9fff]|[^\W\d_])")


@dataclass(frozen=True)
class _Tok:
    raw: str
    fold: str
    initial: bool


@dataclass(frozen=True)
class _Item:
    kind: str
    value: Any
    raw: str
    pos: int  # index of first token covered
    span: int = 1


def _has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _tokenize(sentence: str) -> tuple[list[_Tok], bool]:
    sentence = unicodedata.normalize("NFKC", sentence)
    zh = _has_cjk(sentence)
    raw_tokens = (_ZH_TOKEN_RE if zh else _LATIN_TOKEN_RE).findall(sentence)
    toks = [_Tok(t, _fold(t), i == 0) for i, t in enumerate(raw_tokens)]
    return toks, zh


def detect_language(text: str) -> str:
    """Best-effort ``en|es|fr|de|zh`` detection (defaults to ``en``)."""
    if _has_cjk(text):
        return "zh"
    toks, _ = _tokenize(text)
    scores = {lang: 0.0 for lang in ("en", "es", "fr", "de")}
    folds = [t.fold for t in toks]
    for lang in scores:
        scores[lang] += sum(1 for f in folds if f in _MARKERS[lang])
    for n in range(1, _LAT_MAX + 1):
        for i in range(len(folds) - n + 1):
            key = " ".join(folds[i:i + n])
            for lang in _KEY_LANGS.get(key, ()):
                if lang in scores:
                    scores[lang] += 2.0 / len(_KEY_LANGS[key])
    best = max(scores.values())
    if best <= 0:
        return "en"
    for lang in ("en", "es", "fr", "de"):
        if scores[lang] == best:
            return lang
    return "en"


def _is_proper_name(tok: _Tok, prev: _Tok | None, lang: str) -> bool:
    raw = tok.raw
    if not raw[:1].isupper() or (len(raw) > 1 and raw.isupper()) or _NUM_RE.match(raw):
        return False
    if tok.fold in _LEX or tok.fold in _FUNCTION_WORDS or len(tok.fold) < 2:
        return False
    if _has_cjk(raw) or not raw.isalpha():
        return False
    if lang == "de" and prev is not None and prev.fold in _GERMAN_DETERMINERS:
        return False
    return True


def _classify(toks: Sequence[_Tok], zh: bool, lang: str) -> list[_Item]:
    sep = "" if zh else " "
    maxn = _ZH_MAX if zh else _LAT_MAX
    items: list[_Item] = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        if _NUM_RE.match(tok.fold):
            items.append(_Item("num", float(tok.fold.replace(",", "")), tok.raw, i))
            i += 1
            continue
        hit: tuple[int, tuple[str, str]] | None = None
        for n in range(min(maxn, len(toks) - i), 0, -1):
            key = sep.join(t.fold for t in toks[i:i + n])
            found = _LEX.get(key)
            if found is not None:
                hit = (n, found)
                break
        if hit is not None:
            n, (kind, value) = hit
            items.append(_Item(kind, value, sep.join(t.raw for t in toks[i:i + n]), i, n))
            i += n
            continue
        prev = toks[i - 1] if i > 0 else None
        if _is_proper_name(tok, prev, lang):
            items.append(_Item("actor", tok.fold, tok.raw, i))
        else:
            items.append(_Item("other", tok.fold, tok.raw, i))
        i += 1
    return items


_OP_SKIP = frozenset({"other", "unit", "dem"})


@dataclass
class _Parse:
    intents: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    actors: list[str] = field(default_factory=list)
    constraints: list[SemanticConstraint] = field(default_factory=list)
    sort_attr: str | None = None
    sort_desc: bool = False
    agg_fn: str | None = None
    agg_attr: str | None = None
    or_combined: bool = False
    incomplete: list[str] = field(default_factory=list)


def _parse_items(items: Sequence[_Item], p: _Parse | None = None) -> _Parse:
    p = p or _Parse()
    consumed: set[int] = set()
    for idx, it in enumerate(items):
        if it.kind == "intent":
            name, _, fn = str(it.value).partition(":")
            p.intents.append(name)
            if fn and p.agg_fn is None:
                p.agg_fn = fn
        elif it.kind == "entity":
            p.entities.append(it.value)
        elif it.kind == "actor":
            p.actors.append(it.value)
        elif it.kind == "dir" and it.value == "desc":
            p.sort_desc = True
    for idx, it in enumerate(items):
        attr: str | None = None
        attr_idx: int | None = None
        if it.kind == "attr_op":
            attr, op = str(it.value).split("|")
        elif it.kind == "op":
            op = str(it.value)
            for k in range(idx - 1, -1, -1):
                if items[k].kind == "attr":
                    attr, attr_idx = str(items[k].value), k
                    break
        else:
            continue
        number: float | None = None
        num_idx: int | None = None
        for k in range(idx + 1, min(idx + 4, len(items))):
            if items[k].kind == "num":
                number, num_idx = float(items[k].value), k
                break
            if items[k].kind not in _OP_SKIP:
                break
        if attr is None or number is None:
            p.incomplete.append(it.raw)
            continue
        p.constraints.append(SemanticConstraint(attr, op, number))
        if attr_idx is not None:
            consumed.add(attr_idx)
        consumed.add(idx)
        if num_idx is not None:
            consumed.add(num_idx)
        if it.kind == "attr_op":
            consumed.add(idx)
    for idx, it in enumerate(items):
        if it.kind == "num" and idx not in consumed and idx + 1 < len(items) and items[idx + 1].kind == "unit":
            p.constraints.append(SemanticConstraint("amount", "==", float(it.value)))
            consumed.add(idx)
        if it.kind == "unit":
            p.entities.append(str(it.value))
    unconsumed_attr = [it for i, it in enumerate(items) if it.kind == "attr" and not _attr_used(items, i, p)]
    if "sort" in p.intents and unconsumed_attr and p.sort_attr is None:
        p.sort_attr = str(unconsumed_attr[0].value)
    if p.agg_fn is not None and unconsumed_attr and p.agg_attr is None:
        p.agg_attr = str(unconsumed_attr[0].value)
    return p


def _attr_used(items: Sequence[_Item], i: int, p: _Parse) -> bool:
    """An attr is 'used' by a constraint when the nearest following op bound it."""
    attr = str(items[i].value)
    for k in range(i + 1, len(items)):
        if items[k].kind == "attr":
            return False
        if items[k].kind == "op":
            return any(c.attribute == attr for c in p.constraints)
    return False


def _pick_intent(intents: Sequence[str], has_constraints: bool) -> str:
    specific = [i for i in intents if i not in _GENERIC_INTENTS]
    if specific:
        return specific[0]
    if "query" in intents:
        return "filter" if has_constraints else "query"
    if intents:
        return intents[0]
    return "filter" if has_constraints else "query"


def _assemble(
    p: _Parse, intent: str, actors: Sequence[str], entities: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[SemanticRelation, ...], tuple[SemanticConstraint, ...]]:
    ents = list(dict.fromkeys(entities))
    cons = list(dict.fromkeys(p.constraints))
    primary = ents[0] if ents else "_"
    rels: list[SemanticRelation] = [SemanticRelation(primary, "target_of", intent)]
    for c in cons:
        rels.append(SemanticRelation(primary, "constrained_by", c.attribute))
    if p.sort_attr:
        rels.append(SemanticRelation(primary, "sorted_by", p.sort_attr))
        if p.sort_desc:
            rels.append(SemanticRelation(primary, "sort_direction", "descending"))
    if p.agg_fn:
        rels.append(SemanticRelation(primary, "aggregated_by", p.agg_fn))
        if p.agg_attr:
            rels.append(SemanticRelation(primary, "aggregated_attr", p.agg_attr))
    acts = list(dict.fromkeys(actors))
    if intent == "transfer" and len(acts) >= 2:
        rels.append(SemanticRelation(acts[0], "transfers_to", acts[1]))
    if p.or_combined and len(cons) > 1:
        rels.append(SemanticRelation("constraints", "combined_by", "or"))
    return tuple(acts), tuple(ents), tuple(rels), tuple(cons)


# ---------------------------------------------------------------------------
# Ambiguity detection
# ---------------------------------------------------------------------------

_POLYSEMY: dict[str, tuple[str, ...]] = {
    "bank": ("financial institution", "river bank"),
    "banco": ("financial institution", "bench"),
    "table": ("database table", "furniture"),
    "key": ("cryptographic key", "dictionary/primary key", "physical key"),
    "bug": ("software defect", "insect"),
    "port": ("network port", "harbor"),
    "class": ("programming class", "school class", "category"),
    "cell": ("spreadsheet cell", "biological cell", "battery cell"),
    "python": ("programming language", "snake"),
    "mouse": ("input device", "animal"),
    "avocat": ("lawyer", "avocado"),
    "schloss": ("castle", "lock"),
    "bar": ("chart bar", "pub", "unit of pressure"),
    "plant": ("factory", "vegetation"),
    "right": ("correct", "direction", "entitlement"),
}
_VAGUE: dict[str, str] = {}
for _lang_words in (
    "fast|slow|quick|quickly|soon|large|big|small|reasonable|appropriate|suitable|adequate|recent|several|many|few",
    "rápido|rapido|lento|pronto|grande|pequeño|razonable|apropiado|adecuado|reciente|varios|muchos",
    "rapide|lent|bientôt|bientot|grand|petit|raisonnable|approprié|adapté|récent|plusieurs|beaucoup",
    "schnell|langsam|bald|groß|gross|klein|angemessen|geeignet|angebracht|neulich|mehrere|viele",
    "快|慢|很快|尽快|大|小|合理|适当|恰当|最近|许多|很多",
):
    for _w in _lang_words.split("|"):
        _VAGUE[_fold(_w)] = _w
_NEGATIONS = frozenset(_fold(w) for w in "not no never none nor cannot non ne pas ni nicht kein keine keinen nie nunca 不 没 没有 非 别".split())
_QUANTIFIERS = frozenset(_fold(w) for w in "all every each any todos todas cada cualquier tous toutes chaque tout alle jeder jede jedes irgendein 所有 每 每个 任何 都".split())
_AND = frozenset(_fold(w) for w in "and y et und 和 并且 而且 及".split())
_OR = frozenset(_fold(w) for w in "or o ou oder 或 或者".split())
_CHAR_NEG = frozenset("不没非")


def _simple_tokens(text: str) -> list[str]:
    toks, zh = _tokenize(text)
    if not zh:
        return [t.fold for t in toks]
    out: list[str] = []
    for t in toks:
        out.append(t.fold)
    return out


class AmbiguityDetector:
    """Detects lexical polysemy, vague constraints, scope/negation and referential ambiguity."""

    def detect(self, text: str, language: str | None = None, *, coreference: "CoreferenceResult | None" = None) -> list[SemanticAmbiguity]:
        out: list[SemanticAmbiguity] = []
        out.extend(self.lexical(text))
        out.extend(self.vague(text))
        out.extend(self.scope(text))
        if coreference is None and not _has_cjk(text):
            coreference = CoreferenceResolver().resolve(text, language)
        if coreference is not None:
            out.extend(coreference.ambiguities)
        seen: set[tuple[str, str, str]] = set()
        unique = []
        for amb in out:
            key = (amb.kind, amb.text, amb.detail)
            if key not in seen:
                seen.add(key)
                unique.append(amb)
        return unique

    def lexical(self, text: str) -> list[SemanticAmbiguity]:
        out = []
        for tok in _simple_tokens(text):
            senses = _POLYSEMY.get(tok)
            if senses:
                out.append(SemanticAmbiguity("lexical", tok, f"{tok!r} has multiple senses", senses))
        return out

    def vague(self, text: str) -> list[SemanticAmbiguity]:
        out = []
        toks = _simple_tokens(text)
        zh = _has_cjk(text)
        for i, tok in enumerate(toks):
            if tok in _VAGUE and not (zh and not _CJK_RE.match(tok)):
                out.append(SemanticAmbiguity("vague", _VAGUE[tok], f"{_VAGUE[tok]!r} has no measurable threshold",
                                             ("needs a numeric bound",)))
        return out

    def scope(self, text: str) -> list[SemanticAmbiguity]:
        out: list[SemanticAmbiguity] = []
        toks = _simple_tokens(text)
        neg_at = [i for i, t in enumerate(toks) if t in _NEGATIONS]
        # "ne" alone is not negation in French without "pas"; ignore it unless "pas" present.
        if "ne" in toks and "pas" not in toks:
            neg_at = [i for i in neg_at if toks[i] != "ne"]
        quant_at = [i for i, t in enumerate(toks) if t in _QUANTIFIERS]
        and_at = [i for i, t in enumerate(toks) if t in _AND]
        or_at = [i for i, t in enumerate(toks) if t in _OR]
        for n in neg_at:
            if any(abs(q - n) <= 5 for q in quant_at):
                out.append(SemanticAmbiguity("scope", toks[n], "negation interacts with a quantifier (not-all vs none)",
                                             ("not (all ...)", "all (not ...)")))
                break
        for n in neg_at:
            if any(0 < c - n <= 6 for c in and_at + or_at):
                out.append(SemanticAmbiguity("scope", toks[n], "negation may scope over only the first conjunct or the whole coordination",
                                             ("not (A and/or B)", "(not A) and/or B")))
                break
        if and_at and or_at:
            out.append(SemanticAmbiguity("scope", "and/or", "mixed conjunction and disjunction without grouping",
                                         ("(A and B) or C", "A and (B or C)")))
        return out


# ---------------------------------------------------------------------------
# Coreference
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|(?<=[。！？；])")


@dataclass(frozen=True)
class Mention:
    canonical: str
    surface: str
    sentence: int
    index: int
    kind: str  # entity | person
    number: str  # singular | plural
    definite: bool = False


@dataclass(frozen=True)
class CorefLink:
    surface: str
    sentence: int
    index: int
    kind: str  # pronoun | definite
    antecedent: str | None
    candidates: tuple[str, ...]
    resolved: bool


@dataclass(frozen=True)
class CoreferenceResult:
    sentences: tuple[str, ...]
    mentions: tuple[Mention, ...]
    links: tuple[CorefLink, ...]
    ambiguities: tuple[SemanticAmbiguity, ...]
    entities: tuple[str, ...]

    def antecedent_of(self, surface: str, occurrence: int = 0) -> str | None:
        hits = [l for l in self.links if l.surface.lower() == surface.lower()]
        return hits[occurrence].antecedent if occurrence < len(hits) else None


class CoreferenceResolver:
    """Resolves pronouns and definite noun phrases to canonical entities.

    Salience of a candidate is the sum over its earlier mentions of ``0.5 ** sentence_distance``
    (only the last three sentences count). Several candidates tying for the top salience, or no
    candidate at all, yield a ``referential`` :class:`SemanticAmbiguity` instead of a guess.
    """

    def __init__(self, *, max_distance: int = 2) -> None:
        self.max_distance = max_distance

    def resolve(self, text: str, language: str | None = None) -> CoreferenceResult:
        lang = language if language in LANGUAGES else detect_language(text)
        sentences = tuple(s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip())
        mentions: list[Mention] = []
        links: list[CorefLink] = []
        ambiguities: list[SemanticAmbiguity] = []
        for s_idx, sentence in enumerate(sentences):
            toks, zh = _tokenize(sentence)
            items = _classify(toks, zh, lang)
            for pos, it in enumerate(items):
                prev_fold = toks[it.pos - 1].fold if it.pos > 0 else ""
                if it.kind == "entity":
                    key = _fold(it.raw)
                    number = "plural" if key in _PLURAL else "singular"
                    definite = prev_fold in _DEFINITE_DETS
                    if definite:  # a definite NP denotes its canonical entity (first mention or anaphoric)
                        links.append(CorefLink(it.raw, s_idx, it.pos, "definite", str(it.value), (str(it.value),), True))
                    mentions.append(Mention(str(it.value), it.raw, s_idx, it.pos, "entity", number, definite))
                elif it.kind == "actor":
                    mentions.append(Mention(str(it.value), it.raw, s_idx, it.pos, "person", "singular"))
                elif it.kind in ("pron", "dem"):
                    ptype = self._pronoun_type(it, toks, items, pos)
                    if ptype is None:
                        continue
                    link, amb = self._link(it, ptype, s_idx, mentions)
                    links.append(link)
                    if amb:
                        ambiguities.append(amb)
        entities = tuple(dict.fromkeys(m.canonical for m in mentions if m.kind == "entity"))
        return CoreferenceResult(sentences, tuple(mentions), tuple(links), tuple(ambiguities), entities)

    @staticmethod
    def _pronoun_type(it: _Item, toks: Sequence[_Tok], items: Sequence[_Item], pos: int) -> str | None:
        if it.kind == "pron":
            return str(it.value)
        # demonstratives are pronouns only clause-initially or before a verb, never determiners/complementisers
        nxt = items[pos + 1] if pos + 1 < len(items) else None
        if nxt is not None and nxt.kind == "entity":
            return None
        starts = it.pos == 0
        verbish = nxt is not None and nxt.kind == "other" and nxt.value in _SUBJECT_PRONOUN_FOLLOWERS
        if not (starts or verbish):
            return None
        return "they" if it.value in ("these", "those") else "it"

    def _link(self, it: _Item, ptype: str, s_idx: int, mentions: Sequence[Mention]) -> tuple[CorefLink, SemanticAmbiguity | None]:
        want_person = ptype == "he_she"
        want_plural = ptype == "they"
        scores: dict[str, float] = {}
        for m in mentions:
            dist = s_idx - m.sentence
            if dist > self.max_distance:
                continue
            if want_person:
                if m.kind != "person":
                    continue
            elif want_plural:
                if m.kind != "entity" or m.number != "plural":
                    continue
            else:
                if m.kind != "entity" or m.number != "singular":
                    continue
            scores[m.canonical] = scores.get(m.canonical, 0.0) + 0.5 ** dist
        if want_plural and not scores:
            persons = {m.canonical for m in mentions if m.kind == "person" and s_idx - m.sentence <= self.max_distance}
            if len(persons) >= 2:
                group = "group:" + "+".join(sorted(persons))
                return CorefLink(it.raw, s_idx, it.pos, "pronoun", group, tuple(sorted(persons)), True), None
        if not scores:
            amb = SemanticAmbiguity("referential", it.raw, f"pronoun {it.raw!r} has no antecedent", ())
            return CorefLink(it.raw, s_idx, it.pos, "pronoun", None, (), False), amb
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        top = ranked[0][1]
        tied = tuple(name for name, score in ranked if abs(score - top) < 1e-9)
        if len(tied) > 1:
            amb = SemanticAmbiguity("referential", it.raw, f"pronoun {it.raw!r} has {len(tied)} equally salient antecedents", tied)
            return CorefLink(it.raw, s_idx, it.pos, "pronoun", None, tied, False), amb
        return CorefLink(it.raw, s_idx, it.pos, "pronoun", ranked[0][0], (ranked[0][0],), True), None


# ---------------------------------------------------------------------------
# Code front-ends (Python AST, SQL)
# ---------------------------------------------------------------------------

_AST_OPS: dict[type, str] = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<=", ast.Eq: "==", ast.NotEq: "!="}
_FLIP = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "!=": "!="}
_CALL_INTENTS: dict[str, str] = {
    "sorted": "sort", "sort": "sort", "len": "aggregate:count", "sum": "aggregate:sum",
    "min": "aggregate:min", "max": "aggregate:max", "mean": "aggregate:avg", "average": "aggregate:avg",
    "avg": "aggregate:avg", "count": "aggregate:count", "filter": "filter", "append": "create",
    "add": "create", "insert": "create", "remove": "delete", "pop": "delete", "clear": "delete",
    "delete": "delete", "update": "update",
}


def _name_words(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [_fold(w) for w in re.split(r"[_\W]+", spaced) if w]


def _canon_attr(word: str) -> str:
    key = _fold(word)
    hit = _LEX.get(key)
    return str(hit[1]) if hit and hit[0] == "attr" else key


def _canon_entity(word: str) -> str:
    key = _fold(word)
    hit = _LEX.get(key)
    if hit and hit[0] == "entity":
        return str(hit[1])
    if key.endswith("ies") and len(key) > 4:
        return key[:-3] + "y"
    if key.endswith("s") and not key.endswith("ss") and len(key) > 3:
        return key[:-1]
    return key


def _entity_from_name(name: str) -> str | None:
    for w in _name_words(name):
        hit = _LEX.get(w)
        if hit and hit[0] == "entity":
            return str(hit[1])
    return None


class _PyCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.parse = _Parse()
        self._ctx: list[str] = []

    # helpers
    def _intent(self, value: str) -> None:
        name, _, fn = value.partition(":")
        self.parse.intents.append(name)
        if fn and self.parse.agg_fn is None:
            self.parse.agg_fn = fn

    def _entity(self, name: str | None) -> None:
        if name:
            self.parse.entities.append(name)

    @staticmethod
    def _attr_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Attribute):
            return _canon_attr(node.attr)
        if isinstance(node, ast.Name):
            return _canon_attr(node.id)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return _canon_attr(node.slice.value)
        return None

    @staticmethod
    def _const(node: ast.AST) -> float | str | None:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            inner = node.operand.value
            if isinstance(inner, (int, float)) and not isinstance(inner, bool):
                return -float(inner)
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return None
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, str):
                return v
        return None

    # visitors
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for w in _name_words(node.name):
            hit = _LEX.get(w)
            if hit and hit[0] == "intent":
                self._intent(str(hit[1]))
            elif hit and hit[0] == "entity":
                self._entity(str(hit[1]))
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_arg(self, node: ast.arg) -> None:
        self._entity(_entity_from_name(node.arg))

    def visit_Name(self, node: ast.Name) -> None:
        self._entity(_entity_from_name(node.id))

    def visit_Assert(self, node: ast.Assert) -> None:
        self._intent("verify")
        self._ctx.append("assert")
        self.visit(node.test)
        self._ctx.pop()

    def visit_Delete(self, node: ast.Delete) -> None:
        self._intent("delete")
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if isinstance(node.op, ast.Or):
            self.parse.or_combined = True
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        added = False
        for i, op in enumerate(node.ops):
            sym = _AST_OPS.get(type(op))
            if sym is None:
                continue
            left, right = operands[i], operands[i + 1]
            lc, rc = self._const(left), self._const(right)
            if rc is not None and lc is None and (attr := self._attr_name(left)):
                self.parse.constraints.append(SemanticConstraint(attr, sym, rc))
                added = True
            elif lc is not None and rc is None and (attr := self._attr_name(right)):
                self.parse.constraints.append(SemanticConstraint(attr, _FLIP[sym], lc))
                added = True
        if added and not self._ctx:
            self._intent("verify")
        self.generic_visit(node)

    def _comprehension(self, node: ast.AST, generators: Sequence[ast.comprehension]) -> None:
        has_ifs = any(g.ifs for g in generators)
        self._intent("filter" if has_ifs else "query")
        for gen in generators:
            if isinstance(gen.iter, ast.Name):
                self._entity(_entity_from_name(gen.iter.id) or _canon_entity(gen.iter.id))
            else:
                self.visit(gen.iter)
            self._ctx.append("filter")
            for cond in gen.ifs:
                self.visit(cond)
            self._ctx.pop()
        for child_name in ("elt", "key", "value"):
            child = getattr(node, child_name, None)
            if isinstance(child, ast.AST):
                self.visit(child)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._comprehension(node, node.generators)

    visit_SetComp = visit_ListComp  # type: ignore[assignment]
    visit_GeneratorExp = visit_ListComp  # type: ignore[assignment]

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comprehension(node, node.generators)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        lowered = fname.lower()
        intent = _CALL_INTENTS.get(lowered)
        words_intent: str | None = None
        if intent is None:
            for w in _name_words(fname):
                hit = _LEX.get(w)
                if hit and hit[0] == "intent":
                    words_intent = str(hit[1])
                    break
                if hit and hit[0] == "entity":
                    self._entity(str(hit[1]))
            intent = words_intent
        if intent:
            self._intent(intent)
        base = intent.partition(":")[0] if intent else ""
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            self._entity(_entity_from_name(func.value.id))
        if base == "sort":
            for kw in node.keywords:
                if kw.arg == "key" and isinstance(kw.value, ast.Lambda):
                    attr = self._attr_name(kw.value.body)
                    if attr and self.parse.sort_attr is None:
                        self.parse.sort_attr = attr
                elif kw.arg == "reverse" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    self.parse.sort_desc = True
        elif base == "aggregate" and node.args:
            first = node.args[0]
            target: ast.AST | None = None
            if isinstance(first, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
                target = first.elt
            elif isinstance(first, ast.Attribute):
                target = first
            if target is not None and self.parse.agg_attr is None:
                attr = self._attr_name(target)
                if attr:
                    self.parse.agg_attr = attr
        elif base == "transfer":
            for arg in node.args:
                if isinstance(arg, ast.Name) and _entity_from_name(arg.id) is None and len(arg.id) > 2:
                    self.parse.actors.append(_fold(arg.id))
                else:
                    value = self._const(arg)
                    if isinstance(value, float):
                        self.parse.constraints.append(SemanticConstraint("amount", "==", value))
                        self._entity("money")
        elif base in ("create", "update", "delete", "verify") and words_intent:
            for arg in node.args:
                if isinstance(arg, ast.Name) and _entity_from_name(arg.id) is None and len(arg.id) > 2:
                    self.parse.actors.append(_fold(arg.id))
        self.generic_visit(node)


_SQL_START_RE = re.compile(
    r"^\s*(?:select\s+.+?\s+from\s+(?!the\b|a\b|an\b)\w|insert\s+into\s+(?!the\b|a\b|an\b)\w|"
    r"update\s+(?!the\b|a\b|an\b)\w+\s+set\b|delete\s+from\s+(?!the\b|a\b|an\b)\w)",
    re.IGNORECASE | re.DOTALL,
)
_SQL_COND_RE = re.compile(r"^\(?\s*([\w.]+)\s*(>=|<=|<>|!=|==|=|>|<)\s*(.+?)\s*\)?$", re.DOTALL)
_SQL_AGG_RE = re.compile(r"\b(count|sum|avg|min|max)\s*\(\s*(?:distinct\s+)?([\w.*]+)\s*\)", re.IGNORECASE)
_SQL_CLAUSE_END = r"(?=\bgroup\s+by\b|\border\s+by\b|\blimit\b|\bhaving\b|$)"


def _looks_like_sql(text: str) -> bool:
    return bool(_SQL_START_RE.match(text))


def _sql_value(raw: str) -> float | str | None:
    raw = raw.strip().rstrip(")").strip()
    if len(raw) >= 2 and raw[0] in "'\"" and raw[-1] == raw[0]:
        return raw[1:-1]
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_sql(text: str) -> _Parse:
    stmt = " ".join(text.strip().rstrip(";").split())
    p = _Parse()
    low = stmt.lower()
    where_m = re.search(r"\bwhere\b(.*?)" + _SQL_CLAUSE_END, stmt, re.IGNORECASE)
    if low.startswith("select"):
        m = re.match(r"(?is)select\s+(?P<cols>.*?)\s+from\s+(?P<table>[\w.]+)", stmt)
        if not m:
            raise ValueError("unsupported SQL SELECT")
        p.entities.append(_canon_entity(m.group("table").split(".")[-1]))
        for jm in re.finditer(r"(?i)\bjoin\s+([\w.]+)", stmt):
            p.entities.append(_canon_entity(jm.group(1).split(".")[-1]))
        agg = _SQL_AGG_RE.search(m.group("cols"))
        order_m = re.search(r"\border\s+by\s+(.+?)(?=\blimit\b|$)", stmt, re.IGNORECASE)
        if agg:
            p.intents.append("aggregate")
            p.agg_fn = agg.group(1).lower()
            if agg.group(2) != "*":
                p.agg_attr = _canon_attr(agg.group(2).split(".")[-1])
        elif where_m:
            p.intents.append("filter")
        elif order_m:
            p.intents.append("sort")
        else:
            p.intents.append("query")
        if order_m:
            first = order_m.group(1).split(",")[0].split()
            if first:
                p.sort_attr = _canon_attr(first[0].split(".")[-1])
                p.sort_desc = len(first) > 1 and first[1].lower() == "desc"
    elif low.startswith("insert"):
        m = re.match(r"(?is)insert\s+into\s+([\w.]+)", stmt)
        p.intents.append("create")
        p.entities.append(_canon_entity(m.group(1).split(".")[-1]) if m else "_")
    elif low.startswith("update"):
        m = re.match(r"(?is)update\s+([\w.]+)", stmt)
        p.intents.append("update")
        p.entities.append(_canon_entity(m.group(1).split(".")[-1]) if m else "_")
    elif low.startswith("delete"):
        m = re.match(r"(?is)delete\s+from\s+([\w.]+)", stmt)
        p.intents.append("delete")
        p.entities.append(_canon_entity(m.group(1).split(".")[-1]) if m else "_")
    else:
        raise ValueError("unsupported SQL statement")
    if where_m:
        clause = re.sub(r"(?i)([\w.]+)\s+between\s+(\S+)\s+and\s+(\S+)", r"\1 >= \2 AND \1 <= \3", where_m.group(1))
        if re.search(r"(?i)\sor\s", clause):
            p.or_combined = True
        for cond in re.split(r"(?i)\s+(?:and|or)\s+", clause.strip()):
            cm = _SQL_COND_RE.match(cond.strip())
            if not cm:
                continue
            value = _sql_value(cm.group(3))
            if value is None:
                continue
            op = {"=": "==", "<>": "!="}.get(cm.group(2), cm.group(2))
            p.constraints.append(SemanticConstraint(_canon_attr(cm.group(1).split(".")[-1]), op, value))
    return p


def _looks_like_python(text: str) -> ast.Module | None:
    try:
        tree = ast.parse(text.strip())
    except (SyntaxError, ValueError):
        return None
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, (ast.Name, ast.Constant)):
        return None
    return tree


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------


class SemanticNormalizer:
    """Normalize natural language or code into a :class:`SemanticFrame`."""

    def __init__(self, *, detect_ambiguities: bool = True) -> None:
        self.detect_ambiguities = detect_ambiguities
        self._coref = CoreferenceResolver()
        self._ambiguity = AmbiguityDetector()

    def normalize(self, source: str, language: str | None = None) -> SemanticFrame:
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        hint = (language or "").lower()
        if hint == "sql" or (hint in ("", "auto") and _looks_like_sql(source)):
            return self._from_parse(_parse_sql(source), "sql", ())
        if hint == "python" or hint in ("", "auto"):
            tree = _looks_like_python(source)
            if tree is not None:
                collector = _PyCollector()
                collector.visit(tree)
                return self._from_parse(collector.parse, "python", ())
            if hint == "python":
                raise ValueError("source is not valid Python")
        return self._from_text(source, hint if hint in LANGUAGES else None)

    def normalize_many(self, sources: Iterable[str]) -> list[SemanticFrame]:
        return [self.normalize(s) for s in sources]

    def _from_parse(self, p: _Parse, language: str, ambiguities: Sequence[SemanticAmbiguity],
                    extra_entities: Sequence[str] = ()) -> SemanticFrame:
        intent = _pick_intent(p.intents, bool(p.constraints))
        entities = [*p.entities, *extra_entities]
        if intent == "transfer" and any(c.attribute == "amount" for c in p.constraints) and "money" not in entities:
            entities.append("money")
        actors, ents, rels, cons = _assemble(p, intent, p.actors, entities)
        return SemanticFrame(intent=intent, actors=actors, entities=ents, relations=rels, constraints=cons,
                             ambiguities=tuple(ambiguities), source_language=language)

    def _from_text(self, text: str, language: str | None) -> SemanticFrame:
        lang = language or detect_language(text)
        merged = _Parse()
        for sentence in (s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()):
            toks, zh = _tokenize(sentence)
            items = _classify(toks, zh, lang)
            part = _parse_items(items)
            merged.intents.extend(part.intents)
            merged.entities.extend(part.entities)
            merged.actors.extend(part.actors)
            merged.constraints.extend(part.constraints)
            merged.incomplete.extend(part.incomplete)
            merged.sort_attr = merged.sort_attr or part.sort_attr
            merged.sort_desc = merged.sort_desc or part.sort_desc
            merged.agg_fn = merged.agg_fn or part.agg_fn
            merged.agg_attr = merged.agg_attr or part.agg_attr
            low = {t.fold for t in toks}
            if len(part.constraints) > 1 and low & _OR:
                merged.or_combined = True
        coref = self._coref.resolve(text, lang)
        extra = [l.antecedent for l in coref.links if l.resolved and l.antecedent and not l.antecedent.startswith("group:")
                 and l.antecedent not in {a for a in merged.actors}]
        ambiguities: list[SemanticAmbiguity] = []
        if self.detect_ambiguities:
            ambiguities = self._ambiguity.detect(text, lang, coreference=coref)
            for raw in merged.incomplete:
                ambiguities.append(SemanticAmbiguity("vague", raw, "comparison without a numeric bound or attribute", ()))
        return self._from_parse(merged, lang, ambiguities, extra_entities=extra)


# ---------------------------------------------------------------------------
# Equivalence
# ---------------------------------------------------------------------------

_DIM_WEIGHTS = {"intent": 0.30, "entities": 0.20, "actors": 0.10, "relations": 0.15, "constraints": 0.25}
_INTENT_PARTIAL = {frozenset({"query", "filter"}): 0.5, frozenset({"query", "sort"}): 0.5,
                   frozenset({"query", "aggregate"}): 0.5, frozenset({"filter", "restrict"}): 0.5}


@dataclass(frozen=True)
class SemanticEquivalenceReport:
    score: float
    breakdown: dict[str, float]
    weights_used: dict[str, float]
    digests_equal: bool
    equivalent: bool
    threshold: float
    generated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score, "breakdown": dict(self.breakdown), "weights_used": dict(self.weights_used),
            "digests_equal": self.digests_equal, "equivalent": self.equivalent, "threshold": self.threshold,
        }


def _jaccard(a: Iterable[Any], b: Iterable[Any]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def _constraint_match(a: SemanticConstraint, b: SemanticConstraint) -> float:
    if a.attribute != b.attribute:
        return 0.0
    same_value = (
        abs(float(a.value) - float(b.value)) <= 1e-9
        if isinstance(a.value, float) and isinstance(b.value, float) else a.value == b.value
    )
    if a.operator == b.operator:
        return 1.0 if same_value else 0.5
    return 0.25 if same_value else 0.1


def _constraint_score(a: Sequence[SemanticConstraint], b: Sequence[SemanticConstraint]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    remaining = list(b)
    total = 0.0
    for ca in a:
        best, best_i = 0.0, -1
        for i, cb in enumerate(remaining):
            s = _constraint_match(ca, cb)
            if s > best:
                best, best_i = s, i
        if best_i >= 0:
            total += best
            remaining.pop(best_i)
    return total / max(len(a), len(b))


def score_semantic_equivalence(frame_a: SemanticFrame, frame_b: SemanticFrame, *, threshold: float = 0.85) -> SemanticEquivalenceReport:
    """Structural similarity in ``[0, 1]``; dimensions empty on both sides are not scored."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if frame_a.intent == frame_b.intent:
        intent = 1.0
    else:
        intent = _INTENT_PARTIAL.get(frozenset({frame_a.intent, frame_b.intent}), 0.0)
    breakdown = {
        "intent": intent,
        "entities": _jaccard(frame_a.entities, frame_b.entities),
        "actors": _jaccard(frame_a.actors, frame_b.actors),
        "relations": _jaccard(frame_a.relations, frame_b.relations),
        "constraints": _constraint_score(frame_a.constraints, frame_b.constraints),
    }
    populated = {
        "intent": True,
        "entities": bool(frame_a.entities or frame_b.entities),
        "actors": bool(frame_a.actors or frame_b.actors),
        "relations": bool(frame_a.relations or frame_b.relations),
        "constraints": bool(frame_a.constraints or frame_b.constraints),
    }
    weights = {k: w for k, w in _DIM_WEIGHTS.items() if populated[k]}
    norm = sum(weights.values())
    weights = {k: w / norm for k, w in weights.items()}
    score = sum(weights[k] * breakdown[k] for k in weights)
    same = frame_a.canonical_digest == frame_b.canonical_digest
    score = 1.0 if same else min(score, 0.999999)
    score = max(0.0, min(1.0, score))
    return SemanticEquivalenceReport(
        score=score, breakdown=breakdown, weights_used=weights, digests_equal=same,
        equivalent=score >= threshold, threshold=threshold, generated_at_et=now_et_iso(),
    )


# ---------------------------------------------------------------------------
# Spine export
# ---------------------------------------------------------------------------


def export_semantic_asset(
    item: SemanticFrame | SemanticEquivalenceReport,
    *,
    donor_provenance: dict[str, Any] | None = None,
    causal_evidence_status: CausalEvidenceStatus | str = CausalEvidenceStatus.static_clue,
    compute_cost_usd: float = 0.0,
    version: str = "1.0.0",
) -> PortableIntelligenceAsset:
    """Export a frame or equivalence report as a ``semantic``/``knowledge`` spine asset."""
    if isinstance(item, SemanticFrame):
        payload = {"kind": "semantic_frame", **item.to_dict()}
        name = f"semantic_frame:{item.canonical_digest[:12]}"
        transfer = max(0.0, 1.0 - 0.1 * len(item.ambiguities))
        in_schema = {"source": "str", "language": "en|es|fr|de|zh|python|sql"}
        out_schema = {"frame": "SemanticFrame"}
    elif isinstance(item, SemanticEquivalenceReport):
        payload = {"kind": "semantic_equivalence", **item.to_dict()}
        name = f"semantic_equivalence:{sha256_hex(canonical_json(item.to_dict()))[:12]}"
        transfer = item.score
        in_schema = {"frame_a": "SemanticFrame", "frame_b": "SemanticFrame"}
        out_schema = {"score": "float[0,1]"}
    else:
        raise TypeError("item must be a SemanticFrame or SemanticEquivalenceReport")
    return build_asset(
        family="semantic", name=name, payload=payload, version=version,
        portability=PortabilityTier.universal, causal_evidence_status=causal_evidence_status,
        transfer_score=transfer, compute_cost_usd=compute_cost_usd, donor_provenance=donor_provenance,
        input_schema=in_schema, output_schema=out_schema, preconditions=[],
    )


__all__ = [
    "INTENTS", "LANGUAGES", "AMBIGUITY_KINDS", "SemanticRelation", "SemanticConstraint", "SemanticAmbiguity",
    "SemanticFrame", "SemanticNormalizer", "detect_language", "Mention", "CorefLink", "CoreferenceResult",
    "CoreferenceResolver", "AmbiguityDetector", "SemanticEquivalenceReport", "score_semantic_equivalence",
    "export_semantic_asset",
]
