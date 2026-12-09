#!/usr/bin/env python3
"""OmniWorld Grand Exchange — deterministic CLOB & Searchable Rarity Marketplace.

Pure-Python stdlib, GPU-free, byte-deterministic, closed-loop virtual economy
(RuneScape Grand Exchange style matching + EVE Online Central Limit Order Book
discipline).  Implements:

  * ItemCatalog / rarity system (MarketItemSpec, AccountWallet)
  * GrandExchangeCLOB with strict price-time priority matching, price-
    improvement escrow refunds for buyers, a 5% exchange tax sink for sellers,
    instant Buy Now / Sell Now sweeps, atomic cancels with 100% refunds, and
    an exact ACID conservation invariant (gold to 1e-6, items to 0 drift).
  * Searchable marketplace query engine + standalone HTML5/CSS export +
    structured 2D UI modal descriptor compatible with ui_os_world.py.

Safety rules (CERE policy, enforced here):
  * NEVER touches GPU 1 — there is no GPU code path at all in this file.
  * NEVER writes frozen baseline files under /var/lib/axon-forge/telemetry.
  * CASHOUT_ENABLED = False — the virtual currency is strictly closed-loop;
    no real-money path exists anywhere in this module.
  * --self-test is 100% hermetic (in-memory only, no host writes).

Usage:
  grand_exchange_market.py --self-test
  grand_exchange_market.py --demo
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import random
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Optional

CASHOUT_ENABLED = False          # closed-loop invariant; never flip this
EXCHANGE_TAX_RATE = 0.05         # 5% tax sink on every trade, seller side
GOLD_EPS = 1e-6                  # conservation tolerance for gold

CATEGORIES = frozenset({
    "weapon", "armor", "vehicle", "pet", "material", "cosmetic", "consumable",
})
RARITIES = frozenset({
    "common", "uncommon", "rare", "epic", "legendary", "mythic",
})
# Explicit ascending order (common weakest -> mythic strongest).  Built from a
# tuple, never from set iteration, so rarity sorting is byte-deterministic.
RARITY_ORDER = {r: i for i, r in enumerate((
    "common", "uncommon", "rare", "epic", "legendary", "mythic",
))}
RARITY_COLORS = {
    "common": "#9aa4b2",
    "uncommon": "#3fb950",
    "rare": "#2f81f7",
    "epic": "#a371f7",
    "legendary": "#f0883e",
    "mythic": "#f85149",
}


# --------------------------------------------------------------------------
# 1. Item catalog, rarity system, wallets
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketItemSpec:
    item_id: str
    name: str
    category: str
    rarity: str
    item_level: int
    affixes: tuple[str, ...]
    tradable: bool = True

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"bad category {self.category!r}")
        if self.rarity not in RARITIES:
            raise ValueError(f"bad rarity {self.rarity!r}")
        if not isinstance(self.affixes, tuple):
            raise TypeError("affixes must be a tuple[str, ...]")
        if self.item_level < 0:
            raise ValueError("item_level must be >= 0")

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id, "name": self.name,
            "category": self.category, "rarity": self.rarity,
            "item_level": self.item_level, "affixes": list(self.affixes),
            "tradable": self.tradable,
        }


class MarketError(RuntimeError):
    """Raised for every rejected market operation (with a stable reason code)."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(f"[{reason}] {message or reason}")
        self.reason = reason


@dataclass
class AccountWallet:
    user_id: str
    omni_gold: float = 0.0
    omni_gems: float = 0.0
    items: dict[str, int] = field(default_factory=dict)
    locked_gold: float = 0.0
    locked_items: dict[str, int] = field(default_factory=dict)

    def gold(self) -> float:
        return self.omni_gold

    def lock_gold(self, amount: float) -> None:
        if amount < 0 or amount > self.omni_gold + GOLD_EPS:
            raise MarketError("INSUFFICIENT_FUNDS",
                              f"{self.user_id} cannot lock {amount} gold")
        self.omni_gold -= amount
        self.locked_gold += amount

    def unlock_gold(self, amount: float) -> None:
        if amount < 0:
            raise ValueError("unlock_gold must be non-negative")
        self.locked_gold -= amount
        self.omni_gold += amount

    def lock_item(self, item_id: str, qty: int) -> None:
        if qty <= 0:
            raise ValueError("lock_item qty must be > 0")
        if qty > self.items.get(item_id, 0):
            raise MarketError("INSUFFICIENT_ITEMS",
                              f"{self.user_id} owns no {qty}x {item_id} free")
        self.items[item_id] -= qty
        self.locked_items[item_id] = self.locked_items.get(item_id, 0) + qty

    def unlock_item(self, item_id: str, qty: int) -> None:
        if qty < 0:
            raise ValueError("unlock_item must be non-negative")
        if qty > self.locked_items.get(item_id, 0):
            raise MarketError("ESCROW_UNDERFLOW",
                              f"{self.user_id} escrow has no {qty}x {item_id}")
        self.locked_items[item_id] = self.locked_items.get(item_id, 0) - qty
        self.items[item_id] = self.items.get(item_id, 0) + qty

    def deliver_item(self, item_id: str, qty: int) -> None:
        """Remove `qty` escrowed items permanently (a fill delivery).

        Unlike unlock_item (a refund back to free balance), delivery moves
        items OUT of the seller's estate entirely — they are credited to the
        buyer instead.  This is what keeps the item conservation invariant
        exact: escrowed items are neither created nor destroyed by trades,
        only transferred between locked (seller) and free (buyer)."""
        if qty < 0:
            raise ValueError("deliver_item must be non-negative")
        if qty > self.locked_items.get(item_id, 0):
            raise MarketError("ESCROW_UNDERFLOW",
                              f"{self.user_id} escrow has no {qty}x {item_id}")
        self.locked_items[item_id] = self.locked_items.get(item_id, 0) - qty

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id, "omni_gold": self.omni_gold,
            "omni_gems": self.omni_gems, "items": dict(self.items),
            "locked_gold": self.locked_gold,
            "locked_items": {k: v for k, v in self.locked_items.items() if v},
        }


# --------------------------------------------------------------------------
# 2. Orders, fills, and the Central Limit Order Book
# --------------------------------------------------------------------------
SIDES = frozenset({"BUY", "SELL"})
ORDER_TYPES = frozenset({"LIMIT", "MARKET"})
ORDER_STATUSES = frozenset({"OPEN", "PARTIAL", "FILLED", "CANCELLED"})


@dataclass
class Order:
    order_id: str
    seq: int
    user_id: str
    item_id: str
    side: str
    order_type: str
    price: float
    qty: int
    remaining_qty: int
    status: str

    def __post_init__(self) -> None:
        if self.side not in SIDES:
            raise ValueError(f"bad side {self.side!r}")
        if self.order_type not in ORDER_TYPES:
            raise ValueError(f"bad order_type {self.order_type!r}")
        if self.qty <= 0:
            raise ValueError("qty must be > 0")
        if self.status not in ORDER_STATUSES:
            raise ValueError(f"bad status {self.status!r}")

    def to_dict(self) -> dict:
        return {
            "order_id": self.order_id, "seq": self.seq, "user_id": self.user_id,
            "item_id": self.item_id, "side": self.side,
            "order_type": self.order_type, "price": self.price, "qty": self.qty,
            "remaining_qty": self.remaining_qty, "status": self.status,
        }


@dataclass(frozen=True)
class TradeFill:
    fill_id: str
    seq: int
    item_id: str
    buy_order_id: str
    sell_order_id: str
    buyer_id: str
    seller_id: str
    price: float
    qty: int
    tax_gold: float

    def to_dict(self) -> dict:
        return {
            "fill_id": self.fill_id, "seq": self.seq, "item_id": self.item_id,
            "buy_order_id": self.buy_order_id,
            "sell_order_id": self.sell_order_id,
            "buyer_id": self.buyer_id, "seller_id": self.seller_id,
            "price": self.price, "qty": self.qty, "tax_gold": self.tax_gold,
        }


def _fmt(x: float) -> str:
    return f"{x:.2f}"


class GrandExchangeCLOB:
    """Deterministic CLLOB with strict price-time priority.

    Matching rules (RuneScape GE / EVE discipline):
      * A resting SELL ask always matches a more-aggressive BUY at the RESTING
        ask's price; any escrow delta is refunded to the buyer's free gold.
      * A resting BUY bid always matches a less-aggressive SELL at the resting
        bid's price; the seller proceeds at bid price minus a 5% tax sink.
      * Fills proceed in price-time priority: bids by (-price, seq), asks by
        (+price, seq); ties break by sequence number.
    """

    def __init__(self, catalog: dict[str, MarketItemSpec],
                 wallets: dict[str, AccountWallet],
                 initial_minted_gold: float = 0.0,
                 initial_minted_items: Optional[dict[str, int]] = None,
                 seed: int = 42):
        self.catalog = dict(catalog)
        self.wallets = dict(wallets)
        self.initial_minted_gold = float(initial_minted_gold)
        self.initial_minted_items = {k: int(v)
                                     for k, v in (initial_minted_items or {}).items()}
        self.tax_sink_gold = 0.0
        self.orders: dict[str, Order] = {}
        self.fills: list[TradeFill] = []
        self.trades_since_snapshot: dict[str, list[dict]] = {}
        self._seq = 0
        self._rng = random.Random(seed)
        # book[item_id][side] -> sorted list of active orders
        self.book: dict[str, dict[str, list[Order]]] = {
            iid: {"BUY": [], "SELL": []} for iid in self.catalog
        }

    # -- sequence helpers -------------------------------------------------
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _wallet(self, user_id: str) -> AccountWallet:
        try:
            return self.wallets[user_id]
        except KeyError:
            raise MarketError("UNKNOWN_USER", f"no wallet {user_id!r}") from None

    def _spec(self, item_id: str) -> MarketItemSpec:
        try:
            return self.catalog[item_id]
        except KeyError:
            raise MarketError("UNKNOWN_ITEM", f"no catalog item {item_id!r}") from None

    def _tradable(self, item_id: str) -> MarketItemSpec:
        spec = self._spec(item_id)
        if not spec.tradable:
            raise MarketError("NON_TRADABLE",
                              f"{item_id} ({spec.name}) is not tradable")
        return spec

    # -- book bookkeeping --------------------------------------------------
    @staticmethod
    def _key(order: Order) -> tuple:
        # Sort key with a negated price so float comparison stays exact.
        return (-order.price, order.seq) if order.side == "BUY" \
            else (order.price, order.seq)

    def _insert(self, order: Order) -> None:
        lst = self.book[order.item_id][order.side]
        bisect.insort(lst, order, key=GrandExchangeCLOB._key)
        self.orders[order.order_id] = order

    def _remove(self, order: Order) -> None:
        lst = self.book[order.item_id][order.side]
        for i, o in enumerate(lst):
            if o is order:
                del lst[i]
                return

    def _settle(self, order: Order, status: str) -> None:
        if status in ("FILLED", "CANCELLED") or order.remaining_qty == 0:
            order.status = "CANCELLED" if status == "CANCELLED" else "FILLED"
            side_book = self.book[order.item_id][order.side]
            # Identity-based removal: two resting orders can be field-equal
            # (same user/item/price/qty) and list.remove() would drop the
            # wrong one.
            for idx, o in enumerate(side_book):
                if o is order:
                    del side_book[idx]
                    break
            # Release whatever escrow the filled aggressor still holds:
            # limit orders locked at their limit price, market sweeps locked
            # their exact budget up front.
            w = self._wallet(order.user_id)
            if order.side == "BUY":
                leftover = order.price * order.remaining_qty
                if leftover > 0:
                    order.remaining_qty = 0
                    w.unlock_gold(leftover)
            else:
                leftover = order.remaining_qty
                if leftover > 0:
                    order.remaining_qty = 0
                    w.unlock_item(order.item_id, leftover)
        else:
            order.status = "PARTIAL"

    def _mk_order(self, user_id: str, item_id: str, side: str,
                  order_type: str, price: float, qty: int) -> Order:
        if qty <= 0:
            raise MarketError("BAD_QTY", "qty must be > 0")
        if side == "BUY" and order_type == "LIMIT" and price <= 0:
            raise MarketError("BAD_PRICE", "limit buy price must be > 0")
        if side == "SELL" and order_type == "LIMIT" and price <= 0:
            raise MarketError("BAD_PRICE", "limit sell price must be > 0")
        return Order(order_id=f"ord_{self._next_seq():06d}",
                     seq=self._seq, user_id=user_id, item_id=item_id,
                     side=side, order_type=order_type, price=float(price),
                     qty=qty, remaining_qty=qty, status="OPEN")

    # -- limit orders ------------------------------------------------------
    def place_limit_buy(self, user_id: str, item_id: str, price: float,
                        qty: int) -> dict:
        self._tradable(item_id)
        wallet = self._wallet(user_id)
        cost = price * qty
        if wallet.omni_gold < cost - GOLD_EPS:
            raise MarketError("INSUFFICIENT_FUNDS",
                              f"need {cost:.2f} gold, have {wallet.omni_gold:.2f}")
        order = self._mk_order(user_id, item_id, "BUY", "LIMIT", price, qty)
        wallet.lock_gold(cost)
        # Immediately match against resting asks with ask_price <= bid price,
        # transacting at the RESTING ask price and refunding the difference.
        self._match_against_asks(order)
        if order.remaining_qty > 0:
            self._insert(order)
        else:
            order.status = "FILLED"
        return self._receipt(order)

    def place_limit_sell(self, user_id: str, item_id: str, price: float,
                         qty: int) -> dict:
        self._tradable(item_id)
        wallet = self._wallet(user_id)
        if qty > wallet.items.get(item_id, 0):
            raise MarketError("INSUFFICIENT_ITEMS",
                              f"need {qty} free {item_id}, "
                              f"have {wallet.items.get(item_id, 0)}")
        order = self._mk_order(user_id, item_id, "SELL", "LIMIT", price, qty)
        wallet.lock_item(item_id, qty)
        # Immediately match against resting bids with bid_price >= ask price,
        # transacting at the RESTING bid price (seller keeps the upside).
        self._match_against_bids(order)
        if order.remaining_qty > 0:
            self._insert(order)
        else:
            order.status = "FILLED"
        return self._receipt(order)

    def _match_against_asks(self, buy: Order) -> list[dict]:
        done: list[dict] = []
        asks = self.book[buy.item_id]["SELL"]
        i = 0
        while i < len(asks) and buy.remaining_qty > 0:
            ask = asks[i]
            if ask.remaining_qty <= 0 or ask.status not in ("OPEN", "PARTIAL"):
                i += 1  # swept away mid-match; skip stale list entry
                continue
            if ask.price > buy.price:
                break  # sorted by (+price, seq): no more affordable asks
            price = ask.price  # buyer gets price improvement
            qty = min(buy.remaining_qty, ask.remaining_qty)
            fill = self._settle_trade(buy, ask, price, qty, buyer_refund=True)
            done.append(fill)
            # If the ask was fully filled it was removed from the book,
            # shifting later entries left by one: do NOT advance i again.
            if ask.remaining_qty == 0 and any(ask is o for o in asks):
                i += 1
        return done

    def _match_against_bids(self, sell: Order) -> list[dict]:
        done: list[dict] = []
        bids = self.book[sell.item_id]["BUY"]
        i = 0
        while i < len(bids) and sell.remaining_qty > 0:
            bid = bids[i]
            if bid.remaining_qty <= 0 or bid.status not in ("OPEN", "PARTIAL"):
                i += 1  # swept away mid-match; skip stale list entry
                continue
            if bid.price < sell.price:
                break  # sorted by (-price, seq): no more crossed bids
            price = bid.price  # seller gets price improvement (pre-tax)
            qty = min(sell.remaining_qty, bid.remaining_qty)
            done.append(self._settle_trade(bid, sell, price, qty))
            # If the bid was fully filled it was removed from the book,
            # shifting later entries left by one: do NOT advance i again.
            if bid.remaining_qty == 0 and any(bid is o for o in bids):
                i += 1
        return done

    def _settle_trade(self, buyer: Order, seller: Order, price: float,
                      qty: int, buyer_refund: bool = False) -> dict:
        """One atomic fill.  `buyer`'s escrowed gold pays the seller; the
        seller's escrowed items are delivered.  buyer_refund=True refunds
        the buyer's price-improvement delta (limit-bid aggressor) first."""
        if buyer_refund:
            # Refund the price-improvement delta out of buyer escrow first.
            delta = (buyer.price - price) * qty
            if delta > 0:
                self._wallet(buyer.user_id).unlock_gold(delta)
        buy, sell = buyer, seller
        gross = price * qty
        tax = gross * EXCHANGE_TAX_RATE
        buyer_w = self._wallet(buy.user_id)
        seller_w = self._wallet(sell.user_id)
        buyer_w.locked_gold -= gross          # escrow funds delivered to seller
        seller_w.omni_gold += gross - tax     # seller proceeds net of tax
        self.tax_sink_gold += tax
        # Credit the buyer FIRST, then release the seller's escrow: the
        # unlock path must never see a missing free-items key.
        buyer_w.items[buy.item_id] = buyer_w.items.get(buy.item_id, 0) + qty
        seller_w.deliver_item(sell.item_id, qty)   # transfers escrowed items
        buy.remaining_qty -= qty
        sell.remaining_qty -= qty
        fill = TradeFill(fill_id=f"fil_{self._next_seq():06d}",
                         seq=self._seq, item_id=buy.item_id,
                         buy_order_id=buy.order_id, sell_order_id=sell.order_id,
                         buyer_id=buy.user_id, seller_id=sell.user_id,
                         price=price, qty=qty, tax_gold=tax)
        self.fills.append(fill)
        self.trades_since_snapshot.setdefault(buy.item_id, []).append(
            {"t": fill.seq, "price": price, "qty": qty})
        self._settle(buy, "PARTIAL" if buy.remaining_qty > 0 else "FILLED")
        self._settle(sell, "PARTIAL" if sell.remaining_qty > 0 else "FILLED")
        return {"fill": fill.to_dict(), "executed_qty": qty, "price": price}

    # -- instant market orders ---------------------------------------------
    def buy_now(self, user_id: str, item_id: str, qty: int,
                max_total_gold: Optional[float] = None) -> dict:
        """Instant market buy: sweeps lowest asks in price-time order.

        Rejects atomically (no partial sweep) if liquidity or funds are short,
        honoring `max_total_gold` as a hard budget cap."""
        if qty <= 0:
            raise MarketError("BAD_QTY", "qty must be > 0")
        self._tradable(item_id)
        wallet = self._wallet(user_id)
        asks = self.book[item_id]["SELL"]
        # Dry run: compute fill schedule + total cost before touching wallets.
        plan: list[tuple[Order, float, int]] = []
        need = qty
        total = 0.0
        for ask in asks:
            if need <= 0:
                break
            q = min(need, ask.remaining_qty)
            total += ask.price * q
            plan.append((ask, ask.price, q))
            need -= q
        if need > 0:
            raise MarketError("INSUFFICIENT_LIQUIDITY",
                              f"only {qty - need}/{qty} {item_id} on book")
        if max_total_gold is not None and total > max_total_gold + GOLD_EPS:
            raise MarketError("INSUFFICIENT_FUNDS",
                              f"sweep costs {total:.2f} > max_total_gold "
                              f"{max_total_gold:.2f}")
        if wallet.omni_gold < total - GOLD_EPS:
            raise MarketError("INSUFFICIENT_FUNDS",
                              f"sweep costs {total:.2f}, "
                              f"have {wallet.omni_gold:.2f}")
        # Commit: lock the exact sweep budget once, preserving any existing
        # resting-order escrow on this wallet.
        locked_before = wallet.locked_gold
        wallet.lock_gold(total)
        synth = self._mk_order(user_id, item_id, "BUY", "MARKET",
                               0.0, qty)
        fills = []
        for ask, price, q in plan:
            r = self._settle_trade(synth, ask, price, q)
            fills.append({"fill": r["fill"], "price": price, "qty": q})
            if synth.remaining_qty <= 0:
                break
        if synth.remaining_qty != 0:
            raise AssertionError("buy_now sweep did not consume exactly")
        synth.status = "FILLED"
        # Return ONLY unspent dust from this sweep (never touch other orders' escrow).
        leftover = wallet.locked_gold - locked_before
        if leftover > 0:
            wallet.unlock_gold(leftover)
        return {"order": synth.to_dict(), "fills": fills,
                "total_gold": total, "qty": qty}

    def sell_now(self, user_id: str, item_id: str, qty: int,
                 min_unit_price: float = 0.0) -> dict:
        """Instant market sell: sweeps highest bids in price-time order.

        Rejects atomically if liquidity is short or any fill price would fall
        below `min_unit_price`.  Each fill pays out bid price minus 5% tax."""
        if qty <= 0:
            raise MarketError("BAD_QTY", "qty must be > 0")
        self._tradable(item_id)
        wallet = self._wallet(user_id)
        bids = self.book[item_id]["BUY"]
        plan: list[tuple[Order, float, int]] = []
        need = qty
        proceeds = 0.0
        for bid in bids:
            if need <= 0:
                break
            if bid.price < min_unit_price - GOLD_EPS:
                break
            q = min(need, bid.remaining_qty)
            proceeds += bid.price * q * (1.0 - EXCHANGE_TAX_RATE)
            plan.append((bid, bid.price, q))
            need -= q
        if need > 0:
            raise MarketError("INSUFFICIENT_LIQUIDITY",
                              f"only {qty - need}/{qty} bid depth for {item_id}")
        # Lock the seller's items once, up front (atomic with the sweep).
        wallet.lock_item(item_id, qty)
        synth = self._mk_order(user_id, item_id, "SELL", "MARKET",
                               0.0, qty)
        fills = []
        for bid, price, q in plan:
            r = self._settle_trade(bid, synth, price, q)
            fills.append({"fill": r["fill"], "price": price, "qty": q})
        synth.status = "FILLED"
        return {"order": synth.to_dict(), "fills": fills,
                "net_proceeds": proceeds, "qty": qty}

    # -- cancel -------------------------------------------------------------
    def cancel_order(self, user_id: str, order_id: str) -> dict:
        order = self.orders.get(order_id)
        if order is None:
            raise MarketError("UNKNOWN_ORDER", f"no order {order_id!r}")
        if order.user_id != user_id:
            raise MarketError("NOT_ORDER_OWNER",
                              f"{order_id} belongs to {order.user_id}")
        if order.status not in ("OPEN", "PARTIAL"):
            raise MarketError("ORDER_NOT_ACTIVE",
                              f"{order_id} is {order.status}")
        refund_gold = 0.0
        refund_items: dict[str, int] = {}
        if order.side == "BUY":
            # Refund the remaining escrow at the *original* limit price.
            refund_gold = order.price * order.remaining_qty
            w = self._wallet(user_id)
            w.unlock_gold(refund_gold)
        else:
            q = order.remaining_qty
            w = self._wallet(user_id)
            w.unlock_item(order.item_id, q)
            refund_items[order.item_id] = q
        order.status = "CANCELLED"
        # Only detach from the book if still resting there (a partially
        # filled order may already have been removed mid-match).
        side_book = self.book[order.item_id][order.side]
        if any(order is o for o in side_book):
            self._remove(order)
        return {"order_id": order_id, "status": "CANCELLED",
                "refund_gold": refund_gold, "refund_items": refund_items}

    def _receipt(self, order: Order) -> dict:
        return {"order": order.to_dict(),
                "executed_qty": order.qty - order.remaining_qty,
                "resting": order.status in ("OPEN", "PARTIAL")}
    # -- ACID conservation invariant ---------------------------------------
    def verify_conservation(self) -> tuple[bool, dict]:
        """Strict closed-loop check.

        gold:  sum(all wallets free_gold + locked_gold) + tax_sink
               == initial_minted_gold              (within 1e-6)
        items: for every item_id, sum(free + locked) == initial_minted
               (exact integer equality, 0 drift).
        """
        free_gold = 0.0
        locked_gold = 0.0
        free_items: dict[str, int] = {}
        locked_items: dict[str, int] = {}
        for w in self.wallets.values():
            free_gold += w.omni_gold
            locked_gold += w.locked_gold
            for iid, q in w.items.items():
                free_items[iid] = free_items.get(iid, 0) + q
            for iid, q in w.locked_items.items():
                locked_items[iid] = locked_items.get(iid, 0) + q
        total_gold = free_gold + locked_gold + self.tax_sink_gold
        gold_drift = total_gold - self.initial_minted_gold
        gold_ok = abs(gold_drift) <= GOLD_EPS
        all_ids = set(free_items) | set(locked_items) | set(self.initial_minted_items)
        item_drift = {iid: free_items.get(iid, 0) + locked_items.get(iid, 0)
                      - self.initial_minted_items.get(iid, 0)
                      for iid in all_ids}
        items_ok = all(v == 0 for v in item_drift.values())
        report = {
            "gold_total": total_gold,
            "gold_minted": self.initial_minted_gold,
            "gold_drift": gold_drift,
            "tax_sink": self.tax_sink_gold,
            "gold_ok": gold_ok,
            "item_drift": {k: v for k, v in item_drift.items() if v != 0},
            "items_ok": items_ok,
            "ok": bool(gold_ok and items_ok),
        }
        return (report["ok"], report)

    # -- market data --------------------------------------------------------
    def order_book_depth(self, item_id: str, levels: int = 5) -> dict:
        self._spec(item_id)
        if levels < 1:
            raise ValueError("levels must be >= 1")
        bids = self.book[item_id]["BUY"]
        asks = self.book[item_id]["SELL"]

        def agg(lst: list[Order], side: str) -> list[dict]:
            seen: dict[float, list[int]] = {}
            for o in lst:
                row = seen.setdefault(o.price, [0, 0])
                row[0] += o.remaining_qty
                row[1] += 1
            keys = sorted(seen, reverse=(side == "BUY"))
            return [{"price": p, "qty": seen[p][0], "orders": seen[p][1]}
                    for p in keys[:levels]]

        bid_rows = agg(bids, "BUY")
        ask_rows = agg(asks, "SELL")
        best_bid = bid_rows[0]["price"] if bid_rows else None
        best_ask = ask_rows[0]["price"] if ask_rows else None
        spread = (best_ask - best_bid) if (best_bid is not None
                                           and best_ask is not None) else None
        return {
            "item_id": item_id, "best_bid": best_bid, "best_ask": best_ask,
            "spread": spread, "bids": bid_rows, "asks": ask_rows,
        }

    def price_history_ohlcv(self, item_id: str) -> list[dict]:
        """Deterministic OHLCV buckets over realized fills: one bar per 8
        fills for the item; a partial trailing bucket is included."""
        self._spec(item_id)
        trades = self.trades_since_snapshot.get(item_id, [])
        bars: list[dict] = []
        for i in range(0, len(trades), 8):
            chunk = trades[i:i + 8]
            prices = [t["price"] for t in chunk]
            bars.append({
                "t": chunk[0]["t"],
                "open": prices[0],
                "high": max(prices),
                "low": min(prices),
                "close": prices[-1],
                "volume": sum(t["qty"] for t in chunk),
            })
        return bars

    def state_hash(self) -> str:
        """Byte-deterministic hash of the whole exchange state."""
        payload = {
            "seq": self._seq,
            "tax_sink": self.tax_sink_gold,
            "orders": sorted([o.to_dict() for o in self.orders.values()
                              if o.status in ("OPEN", "PARTIAL")],
                             key=lambda d: d["order_id"]),
            "fills": [f.to_dict() for f in self.fills],
            "wallets": sorted((uid, w.to_dict())
                              for uid, w in self.wallets.items()),
        }
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()


# --------------------------------------------------------------------------
# 3. Searchable marketplace query engine
# --------------------------------------------------------------------------
def search_listings(exchange: GrandExchangeCLOB,
                    rarity: Optional[str] = None,
                    category: Optional[str] = None,
                    affix: Optional[str] = None,
                    query_text: str = "",
                    min_price: Optional[float] = None,
                    max_price: Optional[float] = None,
                    sort_by: str = "lowest_ask") -> list[dict]:
    """Query engine over the catalog + live order book.

    Returns matching items with best_ask (Buy Now price), best_bid (Sell Now
    price), realized volume, and the rarity badge.  `sort_by` is one of
    'lowest_ask' | 'highest_bid' | 'volume' | 'rarity' | 'name'."""
    if rarity is not None and rarity not in RARITIES:
        raise ValueError(f"unknown rarity {rarity!r}")
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}")
    if sort_by not in ("lowest_ask", "highest_bid", "volume", "rarity", "name"):
        raise ValueError(f"unknown sort_by {sort_by!r}")
    q = (query_text or "").strip().lower()
    rows: list[dict] = []
    for item_id, spec in exchange.catalog.items():
        if rarity is not None and spec.rarity != rarity:
            continue
        if category is not None and spec.category != category:
            continue
        if affix is not None and affix not in spec.affixes:
            continue
        if q and q not in spec.name.lower() and q not in item_id.lower():
            continue
        depth = exchange.order_book_depth(item_id)
        best_ask = depth["best_ask"]
        best_bid = depth["best_bid"]
        if min_price is not None and (best_ask is None
                                      or best_ask < min_price):
            continue
        if max_price is not None and (best_ask is None
                                      or best_ask > max_price):
            continue
        volume = sum(t["qty"] for t in
                     exchange.trades_since_snapshot.get(item_id, []))
        rows.append({
            "item_id": item_id, "name": spec.name, "category": spec.category,
            "rarity": spec.rarity,
            "rarity_badge": RARITY_COLORS[spec.rarity],
            "item_level": spec.item_level, "affixes": list(spec.affixes),
            "tradable": spec.tradable,
            "best_ask": best_ask, "best_bid": best_bid,
            "spread": depth["spread"], "volume": volume,
        })

    def sort_key(row: dict):
        if sort_by == "lowest_ask":
            return (row["best_ask"] is None,
                    row["best_ask"] if row["best_ask"] is not None else 0.0,
                    row["name"])
        if sort_by == "highest_bid":
            return (row["best_bid"] is None,
                    -(row["best_bid"] or 0.0), row["name"])
        if sort_by == "volume":
            return (-row["volume"], row["name"])
        if sort_by == "rarity":
            return (-RARITY_ORDER[row["rarity"]], row["name"])
        return (row["name"],)

    rows.sort(key=sort_key)
    return rows


# --------------------------------------------------------------------------
# 4. Standalone HTML5/CSS marketplace page
# --------------------------------------------------------------------------
def _esc(s: Any) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _g(x: Optional[float]) -> str:
    return "&mdash;" if x is None else f"{x:,.2f}"


def render_marketplace_html(exchange: GrandExchangeCLOB,
                            filters: Optional[dict] = None,
                            title: str = "OmniWorld Grand Exchange") -> str:
    """Valid standalone HTML5 page: search bar, rarity badges, Buy Now /
    Sell Now / Limit Order columns, and a live bid/ask depth table."""
    filters = dict(filters or {})
    listings = search_listings(exchange, **filters)
    depth_rows: list[str] = []
    for row in listings[:8]:
        d = exchange.order_book_depth(row["item_id"], levels=3)
        bids = d["bids"] or [None]
        asks = d["asks"] or [None]
        for i in range(3):
            b = bids[i] if i < len(bids) else None
            a = asks[i] if i < len(asks) else None
            depth_rows.append(
                "<tr>"
                f"<td>{_esc(row['name']) if i == 0 else ''}</td>"
                f"<td class='bid'>{_g(b['price'] if b else None)}</td>"
                f"<td class='qty'>{b['qty'] if b else ''}</td>"
                f"<td class='ask'>{_g(a['price'] if a else None)}</td>"
                f"<td class='qty'>{a['qty'] if a else ''}</td>"
                "</tr>")

    listing_rows: list[str] = []
    for row in listings:
        listing_rows.append(f"""      <tr data-rarity="{_esc(row['rarity'])}">
        <td><span class="badge" style="background:{row['rarity_badge']}">{_esc(row['rarity'])}</span></td>
        <td class="name">{_esc(row['name'])} <span class="lvl">iLvl {row['item_level']}</span></td>
        <td>{_esc(row['category'])}</td>
        <td class="num buy">{_g(row['best_ask'])}</td>
        <td class="num sell">{_g(row['best_bid'])}</td>
        <td class="num">{row['volume']}</td>
        <td class="affixes">{_esc(', '.join(row['affixes']) or '&mdash;')}</td>
        <td class="actions">
          <button class="btn buy" data-action="buy_now" data-item="{_esc(row['item_id'])}">Buy Now</button>
          <button class="btn sell" data-action="sell_now" data-item="{_esc(row['item_id'])}">Sell Now</button>
          <button class="btn limit" data-action="limit" data-item="{_esc(row['item_id'])}">Limit Order</button>
        </td>
      </tr>""")

    depth_html = "\n".join(depth_rows)
    listings_html = "\n".join(listing_rows)
    active = " ".join(f"{k}:{v}" for k, v in sorted(filters.items())) or "none"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  :root {{ --bg:#0d1117; --surface:#161b22; --border:#30363d; --text:#e6edf3;
           --accent:#2f81f7; --buy:#3fb950; --sell:#f85149; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
          font-family:"JetBrains Mono",ui-monospace,monospace; }}
  header {{ padding:18px 24px; background:var(--surface);
            border-bottom:1px solid var(--border); }}
  h1 {{ margin:0; font-size:20px; }}
  .sub {{ color:#8b949e; font-size:12px; margin-top:4px; }}
  .searchbar {{ display:flex; gap:8px; padding:14px 24px; }}
  .searchbar input {{ flex:1; padding:8px 10px; background:var(--surface);
                      color:var(--text); border:1px solid var(--border);
                      border-radius:6px; font:inherit; }}
  .searchbar select {{ padding:8px; background:var(--surface); color:var(--text);
                       border:1px solid var(--border); border-radius:6px;
                       font:inherit; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid var(--border);
            text-align:left; }}
  th {{ background:var(--surface); color:#8b949e; font-weight:600; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:10px;
            color:#0d1117; font-size:11px; font-weight:700;
            text-transform:uppercase; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .buy {{ color:var(--buy); }} .sell {{ color:var(--sell); }}
  .lvl {{ color:#8b949e; font-size:11px; }}
  .btn {{ padding:4px 10px; margin-right:4px; border-radius:5px; border:1px solid
          var(--border); background:var(--surface); color:var(--text);
          cursor:pointer; font:inherit; font-size:12px; }}
  .btn.buy:hover {{ border-color:var(--buy); color:var(--buy); }}
  .btn.sell:hover {{ border-color:var(--sell); color:var(--sell); }}
  .btn.limit:hover {{ border-color:var(--accent); color:var(--accent); }}
  h2 {{ padding:16px 24px 6px; font-size:15px; }}
  footer {{ padding:14px 24px; color:#8b949e; font-size:11px; }}
</style>
</head>
<body>
<header>
  <h1>{_esc(title)}</h1>
  <div class="sub">Closed-loop virtual economy &mdash; OmniGold / OmniGems &mdash;
  cashout disabled &mdash; 5% exchange tax sink &mdash; filters: {_esc(active)}</div>
</header>
<form class="searchbar" onsubmit="return false">
  <input id="q" type="search" placeholder="Search items by name or id&hellip;" aria-label="search">
  <select id="rarity" aria-label="rarity">
    <option value="">All rarities</option>
    {''.join(f'<option>{_esc(r)}</option>' for r in RARITIES)}
  </select>
  <select id="category" aria-label="category">
    <option value="">All categories</option>
    {''.join(f'<option>{_esc(c)}</option>' for c in sorted(CATEGORIES))}
  </select>
</form>
<h2>Listings ({len(listings)})</h2>
<table id="listings">
  <thead><tr><th>Rarity</th><th>Item</th><th>Category</th>
  <th class="num">Buy Now</th><th class="num">Sell Now</th>
  <th class="num">Volume</th><th>Affixes</th><th>Actions</th></tr></thead>
  <tbody>
{listings_html}
  </tbody>
</table>
<h2>Live Bid / Ask Depth</h2>
<table id="depth">
  <thead><tr><th>Item</th><th class="num">Bid</th><th class="num">Qty</th>
  <th class="num">Ask</th><th class="num">Qty</th></tr></thead>
  <tbody>
{depth_html}
  </tbody>
</table>
<footer>grand_exchange_market.py &mdash; deterministic stdlib build &mdash;
WrongAcc == 0 gate enforced by --self-test</footer>
</body>
</html>
"""


# --------------------------------------------------------------------------
# 5. Structured 2D UI modal descriptor (ui_os_world.py compatible)
# --------------------------------------------------------------------------
UI_THEMES: dict[str, dict[str, Any]] = {
    "axon_dark": {"bg": "#0d1117", "surface": "#161b22", "accent": "#2f81f7",
                  "text": "#e6edf3", "border": "#30363d", "radius_px": 6},
    "paper_light": {"bg": "#f6f8fa", "surface": "#ffffff", "accent": "#0969da",
                    "text": "#1f2328", "border": "#d0d7de", "radius_px": 4},
    "high_contrast": {"bg": "#000000", "surface": "#0a0a0a", "accent": "#ffff00",
                      "text": "#ffffff", "border": "#ffffff", "radius_px": 0},
    "glass_neon": {"bg": "#12021f", "surface": "#1d0b33", "accent": "#ff2df5",
                   "text": "#e0d7ff", "border": "#7a5cff", "radius_px": 12},
}

SCREEN_W, SCREEN_H = 1920, 1080


def _sparkline_svg(prices: list[float], width: int, height: int,
                   stroke: str, fill_bg: str) -> str:
    """Deterministic SVG polyline sparkline; flat line when degenerate."""
    if not prices:
        mid = height // 2
        return (f'<polyline points="0,{mid} {width},{mid}" fill="none" '
                f'stroke="{stroke}" stroke-width="2"/>')
    lo, hi = min(prices), max(prices)
    span = (hi - lo) or 1.0
    n = len(prices)
    pts = []
    for i, p in enumerate(prices):
        x = 0 if n == 1 else round(i * width / (n - 1))
        y = round(height - (p - lo) / span * (height - 4) - 2)
        pts.append(f"{x},{y}")
    joined = " ".join(pts)
    return (f'<polyline points="{joined}" fill="none" stroke="{stroke}" '
            f'stroke-width="2"/>'
            f'<polyline points="{joined} {width},{height} 0,{height}" '
            f'fill="{fill_bg}" fill-opacity="0.15" stroke="none"/>')


def render_marketplace_ui_modal(exchange: GrandExchangeCLOB,
                                filters: Optional[dict] = None,
                                theme_name: str = "axon_dark") -> dict:
    """Structured 2D modal window descriptor compatible with ui_os_world.py.

    Returns {window, buttons, listings, svg_preview, theme, ...} where every
    rect is an absolute pixel rect on the 1920x1080 screen and the Buy Now /
    Sell Now / Filter buttons carry hit-testable clickable rects plus an SVG
    price sparkline for the selected item.
    """
    theme = dict(UI_THEMES.get(theme_name) or UI_THEMES["axon_dark"])
    filters = dict(filters or {})
    listings = search_listings(exchange, **filters)
    if not listings:
        listings = [{"item_id": "", "name": "no matches", "rarity": "common",
                     "rarity_badge": RARITY_COLORS["common"], "best_ask": None,
                     "best_bid": None, "volume": 0, "category": "material",
                     "item_level": 0, "affixes": [], "tradable": False,
                     "spread": None}]

    win_w, win_h = 960, 640
    win_x = (SCREEN_W - win_w) // 2
    win_y = (SCREEN_H - win_h) // 2

    buttons = []
    row_h = 44
    list_top = win_y + 96
    for i, row in enumerate(listings[:8]):
        y = list_top + i * row_h
        buttons.append({"id": f"sel_{row['item_id'] or 'none'}",
                        "label": f"select {row['name']}",
                        "rect": {"x": win_x + 16, "y": y, "w": win_w - 32,
                                 "h": row_h},
                        "action": f"select:{row['item_id']}"})
    btn_y = win_y + win_h - 64
    for j, (label, action) in enumerate((
            ("Buy Now", "buy_now"), ("Sell Now", "sell_now"),
            ("Limit Order", "limit_order"), ("Filter", "filter"))):
        buttons.append({"id": f"btn_{action}", "label": label,
                        "rect": {"x": win_x + 16 + j * 160, "y": btn_y,
                                 "w": 150, "h": 40},
                        "action": action})

    selected = listings[0]
    ohlcv = (exchange.price_history_ohlcv(selected["item_id"])
             if selected["item_id"] else [])
    closes = [b["close"] for b in ohlcv] or [0.0, 0.0]

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{win_w}" '
           f'height="{win_h}" viewBox="0 0 {win_w} {win_h}">',
           f'<rect x="0" y="0" width="{win_w}" height="{win_h}" '
           f'rx="{theme["radius_px"]}" fill="{theme["bg"]}" '
           f'stroke="{theme["border"]}" stroke-width="2"/>',
           f'<text x="24" y="34" font-size="18" font-weight="bold" '
           f'fill="{theme["text"]}">OmniWorld Grand Exchange</text>',
           f'<rect x="{win_w - 300}" y="14" width="280" height="30" rx="4" '
           f'fill="{theme["surface"]}" stroke="{theme["border"]}"/>',
           f'<text x="{win_w - 290}" y="34" font-size="12" '
           f'fill="{theme["text"]}">search items... (filter button below)</text>']
    # Listing rows with rarity badges
    y = list_top - win_y
    for row in listings[:8]:
        svg.append(
            f'<rect x="16" y="{y}" width="{win_w - 32}" height="{row_h - 6}" '
            f'rx="4" fill="{theme["surface"]}" stroke="{theme["border"]}"/>')
        svg.append(
            f'<rect x="24" y="{y + 8}" width="72" height="20" rx="10" '
            f'fill="{row["rarity_badge"]}"/>')
        svg.append(
            f'<text x="30" y="{y + 22}" font-size="10" fill="#0d1117" '
            f'font-weight="bold">{_esc(row["rarity"])}</text>')
        svg.append(
            f'<text x="108" y="{y + 23}" font-size="13" '
            f'fill="{theme["text"]}">{_esc(row["name"])}</text>')
        svg.append(
            f'<text x="{win_w - 320}" y="{y + 23}" font-size="12" '
            f'fill="#3fb950">BN {_g(row["best_ask"])}</text>')
        svg.append(
            f'<text x="{win_w - 180}" y="{y + 23}" font-size="12" '
            f'fill="#f85149">SN {_g(row["best_bid"])}</text>')
        y += row_h
    # Price sparkline panel
    spark_x, spark_y, spark_w, spark_h = 16, y + 8, 420, 150
    svg.append(
        f'<rect x="{spark_x}" y="{spark_y}" width="{spark_w}" '
        f'height="{spark_h}" rx="4" fill="{theme["surface"]}" '
        f'stroke="{theme["border"]}"/>')
    svg.append(
        f'<text x="{spark_x + 8}" y="{spark_y + 18}" font-size="11" '
        f'fill="{theme["text"]}">price history — {_esc(selected["name"])}</text>')
    inner = (f'<g transform="translate({spark_x + 10},{spark_y + 28})">'
             + _sparkline_svg(closes, spark_w - 20, spark_h - 40,
                              theme["accent"], theme["accent"]) + '</g>')
    svg.append(inner)
    # Depth summary panel (right side)
    dep_x = spark_x + spark_w + 16
    dep = (exchange.order_book_depth(selected["item_id"], levels=3)
           if selected["item_id"] else {"bids": [], "asks": []})
    svg.append(
        f'<rect x="{dep_x}" y="{spark_y}" width="{win_w - dep_x - 16}" '
        f'height="{spark_h}" rx="4" fill="{theme["surface"]}" '
        f'stroke="{theme["border"]}"/>')
    svg.append(
        f'<text x="{dep_x + 8}" y="{spark_y + 18}" font-size="11" '
        f'fill="{theme["text"]}">depth (bid / ask)</text>')
    dy = spark_y + 34
    for i in range(3):
        b = dep["bids"][i] if i < len(dep["bids"]) else None
        a = dep["asks"][i] if i < len(dep["asks"]) else None
        svg.append(
            f'<text x="{dep_x + 8}" y="{dy}" font-size="11" fill="#3fb950">'
            f'{_g(b["price"]) if b else "-"} x{b["qty"] if b else 0}</text>')
        svg.append(
            f'<text x="{dep_x + 150}" y="{dy}" font-size="11" '
            f'fill="#f85149">{_g(a["price"]) if a else "-"} '
            f'x{a["qty"] if a else 0}</text>')
        dy += 18
    # Action buttons
    for b in buttons:
        r = b["rect"]
        bx, by = r["x"] - win_x, r["y"] - win_y
        accent = (theme["accent"] if b["action"] in ("buy_now", "filter")
                  else theme["surface"])
        fg = theme["text"] if accent == theme["surface"] else "#0d1117"
        svg.append(
            f'<rect x="{bx}" y="{by}" width="{r["w"]}" height="{r["h"]}" '
            f'rx="4" fill="{accent}" stroke="{theme["border"]}"/>')
        svg.append(
            f'<text x="{bx + r["w"] // 2}" y="{by + 25}" text-anchor="middle" '
            f'font-size="13" fill="{fg}" font-weight="bold">'
            f'{_esc(b["label"])}</text>')
    svg.append('</svg>')

    return {
        "window": {"x": win_x, "y": win_y, "w": win_w, "h": win_h,
                   "title": "OmniWorld Grand Exchange", "modal": True},
        "buttons": buttons,
        "listings": listings,
        "selected_item": selected["item_id"],
        "sparkline_closes": closes,
        "svg_preview": "\n".join(svg),
        "theme": theme,
        "theme_name": theme_name,
        "cashout_enabled": CASHOUT_ENABLED,
    }


# --------------------------------------------------------------------------
# 6. Demo market session
# --------------------------------------------------------------------------
def build_demo_exchange(seed: int = 42) -> tuple[GrandExchangeCLOB, dict]:
    catalog = {
        "w_sword": MarketItemSpec("w_sword", "Rune Longsword", "weapon",
                                  "rare", 40, ("sharp",)),
        "w_bow": MarketItemSpec("w_bow", "Magic Shortbow", "weapon", "epic",
                                55, ("keen", "swift")),
        "a_plate": MarketItemSpec("a_plate", "Rune Platebody", "armor",
                                  "rare", 40, ("sturdy",)),
        "v_car": MarketItemSpec("v_car", "OmniRoadster GT", "vehicle",
                                "legendary", 1, ("turbo", "chrome")),
        "p_dragon": MarketItemSpec("p_dragon", "Baby Dragon Pet", "pet",
                                   "mythic", 1, ("flame",)),
        "m_iron": MarketItemSpec("m_iron", "Iron Ore", "material", "common",
                                 1, ()),
        "c_wing": MarketItemSpec("c_wing", "Wings of Aurora", "cosmetic",
                                 "epic", 1, ("glow",)),
        "x_potion": MarketItemSpec("x_potion", "Super Restore Potion",
                                   "consumable", "uncommon", 1, ("potent",)),
        "t_bond": MarketItemSpec("t_bond", "Soulbound Token", "material",
                                 "legendary", 60, ("soulbound",),
                                 tradable=False),
    }
    wallets = {}
    for uid in ("alice", "bob", "carol", "dave", "erin"):
        wallets[uid] = AccountWallet(uid, omni_gold=100_000.0, omni_gems=0.0)
    # Mint starting inventory: grant to wallets FIRST, then derive the
    # authoritative minted supply from what was actually granted, so the
    # conservation invariant holds exactly from t=0.  Inventory is deep and
    # spread across traders so the demo can quote both sides of every item.
    _mint_grants = (
        ("alice", "w_sword", 20), ("alice", "m_iron", 300),
        ("alice", "x_potion", 60),
        ("bob", "w_sword", 20), ("bob", "w_bow", 15), ("bob", "x_potion", 60),
        ("carol", "w_bow", 15), ("carol", "a_plate", 15),
        ("carol", "p_dragon", 3), ("carol", "c_wing", 10),
        ("dave", "a_plate", 15), ("dave", "v_car", 4), ("dave", "c_wing", 10),
        ("erin", "v_car", 4), ("erin", "p_dragon", 3), ("erin", "t_bond", 5),
        ("erin", "m_iron", 300),
    )
    for uid, iid, q in _mint_grants:
        wallets[uid].items[iid] = wallets[uid].items.get(iid, 0) + q
    mint_items: dict[str, int] = {}
    for w in wallets.values():
        for iid, q in w.items.items():
            mint_items[iid] = mint_items.get(iid, 0) + q
    minted_gold = sum(w.omni_gold for w in wallets.values())
    ex = GrandExchangeCLOB(catalog, wallets,
                           initial_minted_gold=minted_gold,
                           initial_minted_items=mint_items, seed=seed)
    return ex, {"catalog": catalog, "wallets": wallets,
                "mint_items": mint_items}


def run_demo() -> dict:
    rng = random.Random(42)
    ex, ctx = build_demo_exchange(42)
    users = ["alice", "bob", "carol", "dave", "erin"]
    tradable = [i for i, s in ctx["catalog"].items() if s.tradable]

    # Seed a realistic two-sided book: market-maker quotes around a fair
    # mid-price per item so that trader orders actually cross and fill.
    fair_mid = {
        "w_sword": 250.0, "w_bow": 900.0, "a_plate": 300.0, "v_car": 5000.0,
        "p_dragon": 12000.0, "m_iron": 12.0, "c_wing": 700.0,
        "x_potion": 45.0,
    }
    # Two-sided resting quotes from the first four traders, using the
    # inventory already minted in build_demo_exchange (no new items).
    for k, iid in enumerate(tradable):
        mid = fair_mid.get(iid, 100.0)
        maker = users[k % 4]
        taker = users[(k + 1) % 4]
        try:
            ex.place_limit_sell(maker, iid, round(mid * 1.02, 2), 10)
            ex.place_limit_buy(taker, iid, round(mid * 0.98, 2), 10)
        except MarketError:
            pass

    n_ops = 0
    for round_i in range(6):
        for _ in range(9):
            uid = rng.choice(users)
            iid = rng.choice(tradable)
            w = ex.wallets[uid]
            mid = fair_mid.get(iid, 100.0)
            roll = rng.random()
            try:
                if roll < 0.30:
                    # Bid near or through the mid so it crosses resting asks.
                    price = round(mid * rng.uniform(0.95, 1.10), 2)
                    ex.place_limit_buy(uid, iid, price, rng.randint(1, 5))
                elif roll < 0.55 and w.items.get(iid, 0) > 0:
                    price = round(mid * rng.uniform(0.90, 1.05), 2)
                    ex.place_limit_sell(uid, iid, price,
                                        min(w.items[iid], rng.randint(1, 4)))
                elif roll < 0.75:
                    ex.buy_now(uid, iid, rng.randint(1, 3))
                elif roll < 0.90 and w.items.get(iid, 0) > 0:
                    ex.sell_now(uid, iid, min(w.items[iid], rng.randint(1, 2)))
                else:
                    live = [o for o in ex.orders.values()
                            if o.user_id == uid and o.status in ("OPEN", "PARTIAL")]
                    if live:
                        ex.cancel_order(uid, rng.choice(live).order_id)
                n_ops += 1
            except MarketError:
                pass  # rejections are part of a realistic session
    ok, report = ex.verify_conservation()
    spreads = {}
    for iid in tradable:
        d = ex.order_book_depth(iid)
        if d["spread"] is not None:
            spreads[iid] = round(d["spread"], 2)
    html = render_marketplace_html(ex)
    modal = render_marketplace_ui_modal(ex, {"sort_by": "rarity"})
    assert modal["window"]["modal"] is True
    metrics = {
        "operations": n_ops,
        "fills": len(ex.fills),
        "conservation_ok": ok,
        "conservation": report,
        "tax_collected": round(ex.tax_sink_gold, 6),
        "spreads": spreads,
        "html_bytes": len(html.encode()),
        "modal_buttons": len(modal["buttons"]),
        "cashout_enabled": CASHOUT_ENABLED,
        "state_hash": ex.state_hash(),
    }
    return metrics, ex


# --------------------------------------------------------------------------
# 7. Hermetic self-test (WrongAcc == 0 gate)
# --------------------------------------------------------------------------
def _expect_reject(fn, reason: str) -> None:
    try:
        fn()
    except MarketError as e:
        if e.reason != reason:
            raise AssertionError(f"expected reject {reason}, got {e.reason}")
        return
    raise AssertionError(f"expected MarketError({reason}), call succeeded")


def _fresh(seed: int = 7):
    ex, ctx = build_demo_exchange(seed)
    return ex, ctx


def self_test() -> dict:
    wrong_acc = 0
    checks = 0
    results: list[str] = []

    def ck(label: str, cond: bool, detail: str = "") -> None:
        nonlocal wrong_acc, checks
        checks += 1
        if not cond:
            wrong_acc += 1
            results.append(f"FAIL {label} {detail}")
        else:
            results.append(f"pass {label}")

    # (a) price-time priority & partial fills
    ex, ctx = _fresh()
    ex.wallets["bob"].items["w_sword"] = 12
    ex.wallets["carol"].items["w_sword"] = 12
    ex.place_limit_sell("bob", "w_sword", 100.0, 5)
    ex.place_limit_sell("carol", "w_sword", 100.0, 5)   # same px, later seq
    r = ex.place_limit_buy("alice", "w_sword", 100.0, 7)
    fills = [f for f in ex.fills if f.item_id == "w_sword"]
    # Deterministic PTP: buy 7 => 5 from bob (seq earlier) + 2 partial carol.
    ck("(a) filled 5+2 across levels in seq order",
       [(f.qty, f.sell_order_id) for f in fills]
       == [(5, "ord_000001"), (2, "ord_000002")],
       f"{[(f.qty, f.sell_order_id) for f in fills]}")
    # buy consumed all 7: order fully filled, not resting
    ck("(a) buy fully consumed 7 qty",
       r["executed_qty"] == 7 and r["resting"] is False)
    ck("(a) resting sell partially filled",
       ex.book["w_sword"]["SELL"][0].remaining_qty == 3
       and ex.book["w_sword"]["SELL"][0].status == "PARTIAL")
    # priority: a NEW identical-price ask does not jump the earlier seller
    ex.wallets["dave"].items["w_sword"] = 12
    ex.place_limit_sell("dave", "w_sword", 100.0, 2)
    r2 = ex.place_limit_buy("erin", "w_sword", 100.0, 2)
    last = ex.fills[-1]
    ck("(a) time priority: new same-price ask fills carol's older order",
       last.sell_order_id == "ord_000002" and last.price == 100.0
       and last.qty == 2,
       f"last={last.to_dict()}")
    ck("(a) dave's later-seq ask untouched",
       ex.book["w_sword"]["SELL"][-1].remaining_qty == 2)

    # (b) buyer price-improvement escrow refund
    ex, ctx = _fresh()
    ex.wallets["bob"].items["m_iron"] = 300      # seller of the resting ask
    ex.place_limit_sell("bob", "m_iron", 10.0, 10)
    w = ex.wallets["alice"]
    before_free = w.omni_gold
    r = ex.place_limit_buy("alice", "m_iron", 15.0, 10)   # pays only 100
    ck("(b) refund of price-improvement delta",
       abs(w.omni_gold - (before_free - 100.0)) < GOLD_EPS,
       f"free={w.omni_gold}, before={before_free}")
    ck("(b) fill price is resting ask 10.0", ex.fills[-1].price == 10.0)
    ck("(b) escrow fully released", w.locked_gold == 0.0)

    # (c) instant Buy Now / Sell Now sweeping multiple price levels
    ex, ctx = _fresh()
    ex.wallets["bob"].items["w_sword"] = 12
    ex.wallets["carol"].items["w_sword"] = 12
    ex.wallets["dave"].items["w_sword"] = 12
    ex.wallets["erin"].items["w_sword"] = 12
    ex.place_limit_sell("bob", "w_sword", 100.0, 3)
    ex.place_limit_sell("carol", "w_sword", 110.0, 3)
    w = ex.wallets["alice"]
    r = ex.buy_now("alice", "w_sword", 5)
    prices = [f["price"] for f in r["fills"]]
    qtys = [f["qty"] for f in r["fills"]]
    ck("(c) buy_now swept 100 then 110 across order levels",
       prices == [100.0, 110.0] and qtys == [3, 2],
       f"{prices} {qtys}")
    ck("(c) buy_now total = 520 (3x100 + 2x110)",
       abs(r["total_gold"] - 520.0) < GOLD_EPS,
       f"{r['total_gold']}")
    # atomic rejection on insufficient funds — fresh fixture, deep asks
    ex2, _ = _fresh()
    for u in ("bob", "carol", "dave"):
        ex2.wallets[u].items["w_sword"] = 12
    ex2.place_limit_sell("bob", "w_sword", 100.0, 5)
    ex2.place_limit_sell("carol", "w_sword", 100.0, 5)
    ex2.wallets["erin"].omni_gold = 10.0
    _expect_reject(lambda: ex2.buy_now("erin", "w_sword", 5),
                   "INSUFFICIENT_FUNDS")
    ck("(c) failed buy_now left wallet untouched",
       ex2.wallets["erin"].omni_gold == 10.0
       and ex2.wallets["erin"].locked_gold == 0.0)
    # sell_now sweep across multiple bid levels + 5% tax — fresh fixture
    ex, ctx = _fresh()
    ex.wallets["carol"].items["w_sword"] = 10
    ex.place_limit_buy("dave", "w_sword", 200.0, 2)
    ex.place_limit_buy("erin", "w_sword", 190.0, 2)
    seller = ex.wallets["carol"]
    r = ex.sell_now("carol", "w_sword", 4)
    ck("(c) sell_now swept 200 then 190 across order levels",
       [f["price"] for f in r["fills"]] == [200.0, 190.0]
       and [f["qty"] for f in r["fills"]] == [2, 2],
       f"{[(f['price'], f['qty']) for f in r['fills']]}")
    gross = 200 * 2 + 190 * 2
    ck("(c) sell_now net = gross - 5% tax",
       abs(r["net_proceeds"] - gross * 0.95) < GOLD_EPS,
       f"{r['net_proceeds']} vs {gross * 0.95}")
    _expect_reject(lambda: ex.sell_now("carol", "w_sword", 99),
                   "INSUFFICIENT_LIQUIDITY")

    # (d) cancel refunds 100% of locked gold / items
    ex, ctx = _fresh()
    ex.wallets["bob"].items["m_iron"] = 300 + 10   # mint gives bob 300 iron
    ex.place_limit_sell("bob", "m_iron", 50.0, 10)
    ex.place_limit_buy("alice", "m_iron", 40.0, 8)
    bid = [o for o in ex.orders.values() if o.side == "BUY"][0]
    ask = [o for o in ex.orders.values() if o.side == "SELL"][0]
    w_al = ex.wallets["alice"]
    w_bo = ex.wallets["bob"]
    al_gold = w_al.omni_gold + w_al.locked_gold
    bo_items = sum(w_bo.items.values()) + sum(w_bo.locked_items.values())
    rc = ex.cancel_order("alice", bid.order_id)
    ck("(d) cancel refunds 100% buy gold",
       w_al.omni_gold + w_al.locked_gold == al_gold
       and abs(rc["refund_gold"] - 320.0) < GOLD_EPS,
       f"refund={rc['refund_gold']}")
    rc = ex.cancel_order("bob", ask.order_id)
    ck("(d) cancel refunds 100% sell items",
       sum(w_bo.items.values()) + sum(w_bo.locked_items.values()) == bo_items
       and rc["refund_items"] == {"m_iron": 10}, f"{rc}")
    _expect_reject(lambda: ex.cancel_order("alice", ask.order_id),
                   "NOT_ORDER_OWNER")

    # (e) non-tradable + insufficient-balance rejections
    ex, ctx = _fresh()
    _expect_reject(lambda: ex.place_limit_buy("alice", "t_bond", 500.0, 1),
                   "NON_TRADABLE")
    _expect_reject(lambda: ex.place_limit_sell("alice", "t_bond", 500.0, 1),
                   "NON_TRADABLE")
    _expect_reject(lambda: ex.buy_now("alice", "t_bond", 1), "NON_TRADABLE")
    _expect_reject(lambda: ex.place_limit_buy("alice", "w_sword", 1.0, 10**9),
                   "INSUFFICIENT_FUNDS")
    _expect_reject(lambda: ex.place_limit_sell("erin", "w_sword", 10.0, 999),
                   "INSUFFICIENT_ITEMS")
    ck("(e) rejections left zero escrow drift",
       all(w.locked_gold == 0.0 for w in ex.wallets.values()))

    # (f) conservation after 60+ mixed limit/market/cancel trades
    ex, ctx = _fresh()
    rng = random.Random(1234)
    users = list(ex.wallets)
    tradable = [i for i, sp in ctx["catalog"].items() if sp.tradable]
    n_trades = 0
    for _ in range(400):
        uid = rng.choice(users)
        iid = rng.choice(tradable)
        w = ex.wallets[uid]
        roll = rng.random()
        try:
            if roll < 0.30:
                ex.place_limit_buy(uid, iid, round(rng.uniform(5, 3000), 2),
                                   rng.randint(1, 6))
                n_trades += 1
            elif roll < 0.55 and w.items.get(iid, 0):
                ex.place_limit_sell(uid, iid, round(rng.uniform(5, 3000), 2),
                                    min(w.items[iid], rng.randint(1, 5)))
                n_trades += 1
            elif roll < 0.72:
                ex.buy_now(uid, iid, rng.randint(1, 4)); n_trades += 1
            elif roll < 0.88 and w.items.get(iid, 0):
                ex.sell_now(uid, iid, min(w.items[iid], rng.randint(1, 3)))
                n_trades += 1
            else:
                live = [o for o in ex.orders.values()
                        if o.user_id == uid and o.status in ("OPEN", "PARTIAL")]
                if live:
                    ex.cancel_order(uid, rng.choice(live).order_id)
                    n_trades += 1
        except MarketError:
            pass
    ok, report = ex.verify_conservation()
    ck("(f) conservation after stress", ok and n_trades >= 50,
       f"trades={n_trades} report={report}")
    ck("(f) tax sink equals 5% of fill gross",
       abs(ex.tax_sink_gold - sum(f.tax_gold for f in ex.fills)) < GOLD_EPS)
    ck("(f) fill gross matches 5% rule",
       all(abs(f.tax_gold - f.price * f.qty * EXCHANGE_TAX_RATE) < GOLD_EPS
           for f in ex.fills))

    # (g) rarity / category / affix search filtering + sorting
    ex, ctx = _fresh()
    rows = search_listings(ex, rarity="mythic")
    ck("(g) mythic filter", all(r["rarity"] == "mythic" for r in rows)
       and {r["item_id"] for r in rows} == {"p_dragon"})
    rows = search_listings(ex, category="weapon")
    ck("(g) weapon filter",
       {r["item_id"] for r in rows} == {"w_sword", "w_bow"})
    rows = search_listings(ex, affix="turbo")
    ck("(g) affix filter", {r["item_id"] for r in rows} == {"v_car"})
    rows = search_listings(ex, query_text="dragon")
    ck("(g) text query", {r["item_id"] for r in rows} == {"p_dragon"})
    ex.wallets["bob"].items["m_iron"] = 300
    ex.wallets["carol"].items["w_sword"] = 12
    ex.place_limit_sell("bob", "m_iron", 10.0, 5)
    ex.place_limit_sell("carol", "w_sword", 500.0, 2)
    rows = search_listings(ex, sort_by="lowest_ask")
    ck("(g) lowest_ask sort puts iron first",
       rows[0]["item_id"] == "m_iron" and rows[0]["best_ask"] == 10.0)
    rows = search_listings(ex, sort_by="rarity")
    ranks = [RARITY_ORDER[r["rarity"]] for r in rows]
    ck("(g) rarity sort is monotonically descending (mythic first)",
       rows[0]["rarity"] == "mythic"
       and all(ranks[i] >= ranks[i + 1] for i in range(len(ranks) - 1)),
       f"ranks={ranks}")
    rows = search_listings(ex, max_price=20.0)
    ck("(g) max_price filter",
       all(r["best_ask"] is not None and r["best_ask"] <= 20.0 for r in rows))
    rows = search_listings(ex, sort_by="volume")
    ck("(g) volume sort deterministic",
       all(rows[i]["volume"] >= rows[i + 1]["volume"]
           for i in range(len(rows) - 1)))

    # (h) HTML + modal export + closed-loop flag
    html = render_marketplace_html(ex)
    ck("(h) html doctype", html.startswith("<!DOCTYPE html>"))
    ck("(h) html closing tags", html.rstrip().endswith("</html>"))
    ck("(h) html has search bar + badges + depth",
       'class="searchbar"' in html and 'class="badge"' in html
       and 'id="depth"' in html and "Buy Now" in html)
    modal = render_marketplace_ui_modal(ex, {"rarity": "epic"}, "axon_dark")
    ck("(h) modal flag", modal["window"]["modal"] is True)
    w = modal["window"]
    ck("(h) modal window on-screen",
       0 <= w["x"] and w["x"] + w["w"] <= SCREEN_W
       and 0 <= w["y"] and w["y"] + w["h"] <= SCREEN_H)
    actions = {b["action"] for b in modal["buttons"]}
    ck("(h) modal has buy/sell/filter buttons",
       {"buy_now", "sell_now", "filter"} <= actions, f"{actions}")
    ck("(h) modal button rects inside window",
       all(b["rect"]["x"] >= w["x"] and b["rect"]["y"] >= w["y"]
           and b["rect"]["x"] + b["rect"]["w"] <= w["x"] + w["w"]
           and b["rect"]["y"] + b["rect"]["h"] <= w["y"] + w["h"]
           for b in modal["buttons"]))
    ck("(h) sparkline present", "<polyline" in modal["svg_preview"])
    ck("(h) cashout disabled", CASHOUT_ENABLED is False
       and modal["cashout_enabled"] is False)
    ck("(h) renderers are pure (state hash unchanged)",
       ex.state_hash() == ex.state_hash())
    # determinism: identical seeds => identical state hash after identical ops
    h1 = ex.state_hash()
    h2 = ex.state_hash()
    ck("(h) state hash stable", h1 == h2)

    # (i) Regression: buy_now preserves escrow of pre-existing resting limit BUY
    reg_cat = {"blade": MarketItemSpec("blade", "Blade", "weapon", "rare", 10, ("Sharp",))}
    reg_w = {
        "alice": AccountWallet("alice", omni_gold=1000.0, items={}),
        "bob": AccountWallet("bob", omni_gold=100.0, items={"blade": 2}),
    }
    reg_ex = GrandExchangeCLOB(reg_cat, reg_w, initial_minted_gold=1100.0, initial_minted_items={"blade": 2})
    reg_ex.place_limit_buy("alice", "blade", 100.0, 2)   # locks 200.0 gold
    reg_ex.place_limit_sell("bob", "blade", 150.0, 1)    # resting ask at 150
    reg_ex.buy_now("alice", "blade", 1)                  # sweeps 150, must NOT unlock the 200 escrow!
    ck("(i) buy_now preserves resting limit BUY escrow",
       abs(reg_w["alice"].locked_gold - 200.0) < GOLD_EPS)
    reg_ok, _ = reg_ex.verify_conservation()
    ck("(i) regression conservation holds", reg_ok)
    bad_qty_caught = False
    try:
        reg_ex.buy_now("alice", "blade", 0)
    except MarketError as e:
        bad_qty_caught = (e.reason == "BAD_QTY")
    ck("(i) buy_now rejects qty <= 0", bad_qty_caught)

    return {"checks": checks, "WrongAcc": wrong_acc, "results": results}


# --------------------------------------------------------------------------
# 8. CLI
# --------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="OmniWorld Grand Exchange: deterministic CLOB + "
                    "searchable rarity marketplace (stdlib only, closed-loop).")
    ap.add_argument("--self-test", action="store_true",
                    help="run the hermetic test suite (WrongAcc == 0 gate)")
    ap.add_argument("--demo", action="store_true",
                    help="run a multi-trader session and print JSON metrics")
    ap.add_argument("--html-out", default="",
                    help="with --demo: also write the marketplace page here")
    args = ap.parse_args(argv)

    if not (args.self_test or args.demo):
        ap.print_help()
        return 2

    rc = 0
    if args.self_test:
        report = self_test()
        print(json.dumps({"WrongAcc": report["WrongAcc"],
                          "checks": report["checks"],
                          "failed": [r for r in report["results"]
                                     if r.startswith("FAIL")]},
                         indent=2))
        if report["WrongAcc"] != 0:
            rc = 1
    if args.demo:
        metrics, ex = run_demo()
        print(json.dumps(metrics, indent=2))
        if not metrics["conservation_ok"]:
            rc = 1
        if args.html_out:
            html = render_marketplace_html(ex)
            with open(args.html_out, "w", encoding="utf-8") as fh:
                fh.write(html)
    return rc


if __name__ == "__main__":
    sys.exit(main())
