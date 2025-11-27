"""
ga_itinerary_flask_singlefile.py

Single-file Flask app that runs a Genetic Algorithm to produce day-wise itineraries
with hotel, transport, food, POIs, cost estimates and a JSON API.

Run:
    pip install flask pandas numpy
    python ga_itinerary_flask_singlefile.py

Open:
    http://127.0.0.1:5000
"""

from flask import Flask, request, render_template_string, jsonify
import json
import math
import random
import time
from pathlib import Path
import pandas as pd
import numpy as np

# -------------------------
# Configurable Defaults
# -------------------------
DEFAULT_JSON_PATH = 'Unified.json'  # change to your path or upload
DEFAULT_POP_SIZE = 80
DEFAULT_GENERATIONS = 120
DEFAULT_USER_BUDGET = 20000          # INR
DEFAULT_DAYS = 4
DEFAULT_HOURS_PER_DAY = 8
DEFAULT_MEALS_PER_DAY = 3
DEFAULT_LOCAL_TRANSPORT_PER_DAY = 400.0
DEFAULT_BUFFER_PERCENT = 0.12
DEFAULT_MAX_POIS = 8
PREFERRED_CATEGORIES_DEFAULT = ["Beach", "Museum", "Gallery"]
RANDOM_SEED = 42

# Flask app
app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False  # keep order in API responses

# -------------------------
# Utility helpers
# -------------------------
def load_json_safe(path):
    """Load JSON from a path; return a default structure on error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"hotels": [], "transportation": [], "pois": [], "food": []}

def safe_float(x, default=0.0):
    """Robust conversion extracting first numeric token from various formats."""
    try:
        if x is None:
            return default
        s = str(x).replace(",", "").strip()
        tokens = s.split()
        for t in tokens:
            try:
                return float(t)
            except:
                num = ''.join(ch for ch in t if (ch.isdigit() or ch == "."))
                if num:
                    return float(num)
        num = ''.join(ch for ch in s if (ch.isdigit() or ch == "."))
        if num:
            return float(num)
        return default
    except Exception:
        return default

def parse_price_range(price_str):
    """Parse price strings like '1849 - 2149' or '₹1,849' -> mean value."""
    if price_str is None:
        return None
    s = str(price_str).replace(",", "")
    parts = []
    if "-" in s:
        parts = [p.strip() for p in s.split("-") if p.strip()]
    elif "to" in s.lower():
        parts = [p.strip() for p in s.lower().split("to") if p.strip()]
    else:
        parts = [s.strip()]
    nums = []
    for p in parts:
        p_clean = p.replace("₹", "").replace("INR", "").replace("inr", "").strip()
        num = ''.join(ch for ch in p_clean if (ch.isdigit() or ch == "."))
        if num:
            try:
                nums.append(float(num))
            except:
                pass
    if not nums:
        return None
    return float(np.mean(nums))

def estimate_travel_time_km(km):
    """Conservative travel time: avg speed 30 km/h."""
    try:
        km = float(km)
    except:
        km = 0.0
    return km / 30.0

def normalize_list(values):
    arr = np.array(values, dtype=float)
    if arr.size == 0:
        return np.array([])
    if arr.max() == arr.min():
        return np.ones_like(arr)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-12)

# -------------------------
# GA + Daywise Itinerary Engine
# -------------------------
class GAItineraryEngine:
    def __init__(self,
                 data,
                 user_budget=DEFAULT_USER_BUDGET,
                 days=DEFAULT_DAYS,
                 hours_per_day=DEFAULT_HOURS_PER_DAY,
                 pop_size=DEFAULT_POP_SIZE,
                 generations=DEFAULT_GENERATIONS,
                 meals_per_day=DEFAULT_MEALS_PER_DAY,
                 local_transport_per_day=DEFAULT_LOCAL_TRANSPORT_PER_DAY,
                 buffer_percent=DEFAULT_BUFFER_PERCENT,
                 max_pois=DEFAULT_MAX_POIS,
                 preferred_categories=None,
                 seed=RANDOM_SEED):
        random.seed(seed)
        np.random.seed(seed)

        # raw data
        self.data = data or {"hotels": [], "transportation": [], "pois": [], "food": []}
        self.hotels = self.data.get("hotels", []) or []
        self.transports = self.data.get("transportation", []) or []
        self.pois = self.data.get("pois", []) or []
        self.food = self.data.get("food", []) or []

        # params
        self.user_budget = float(user_budget) if user_budget is not None else None
        self.days = int(days)
        self.hours_per_day = float(hours_per_day)
        self.pop_size = int(pop_size)
        self.generations = int(generations)
        self.meals_per_day = int(meals_per_day)
        self.local_transport_per_day = float(local_transport_per_day)
        self.buffer_percent = float(buffer_percent)
        self.max_pois = int(max_pois)
        self.preferred_categories = preferred_categories or PREFERRED_CATEGORIES_DEFAULT

        # processed arrays
        self._preprocess()

    def _preprocess(self):
        # hotels
        for h in self.hotels:
            h["price_num"] = safe_float(h.get("PriceINR", h.get("price", None)), 0.0)
            h["star"] = safe_float(h.get("starrating", h.get("StarRating", h.get("star", 0))), 0.0)

        # transports
        for t in self.transports:
            raw = t.get("Price INR", t.get("PriceINR", t.get("price", t.get("fare", None))))
            parsed = parse_price_range(raw)
            if parsed is None:
                parsed = safe_float(raw, 0.0)
            t["price_num"] = parsed or 0.0
            t["reliability"] = safe_float(t.get("reliability_score", t.get("reliability", 0)), 0.0)

        # pois
        for p in self.pois:
            p["distance_km"] = safe_float(p.get("Distance(KM)", p.get("distance_km", 0)), 0.0)
            fee = p.get("Entry fee", p.get("entry_fee", p.get("entry", "")))
            if isinstance(fee, str) and fee.strip().lower() in ("free", "na", "-", ""):
                p["entry_fee"] = 0.0
            else:
                p["entry_fee"] = safe_float(fee, 0.0)
            p["popularity"] = safe_float(p.get("popularity_score", p.get("popularity", 1.0)), 1.0)
            desc = (p.get("Category", "") or "").lower()
            if "museum" in desc or "gallery" in desc:
                p["duration_h"] = safe_float(p.get("visit_duration_h", 1.5), 1.5)
            elif "beach" in desc:
                p["duration_h"] = safe_float(p.get("visit_duration_h", 1.0), 1.0)
            elif "hill" in desc or "park" in desc:
                p["duration_h"] = safe_float(p.get("visit_duration_h", 1.25), 1.25)
            else:
                p["duration_h"] = safe_float(p.get("visit_duration_h", 1.0), 1.0)

        # food
        for f in self.food:
            f["restaurant_name"] = f.get("name of restaurant", f.get("restaurant", f.get("restaurant_name", "Unknown")))
            f["food_item"] = f.get("food_item", f.get("dish", f.get("name", "Meal")))
            f["price_num"] = safe_float(f.get("priceINR", f.get("price", f.get("price_num", 250))), 250)

        # fallback data if empty
        if not self.hotels:
            self.hotels = [{"Hotel Name": "Default Hotel", "price_num": 2000, "star": 3.5}]
        if not self.transports:
            self.transports = [{"name of transport": "Default Transport", "price_num": 800, "reliability": 60}]
        if not self.food:
            self.food = [{"restaurant_name": "Default Restaurant", "food_item": "Meal", "price_num": 250}]

        # precomputed normalized arrays
        self.n_hotels = len(self.hotels)
        self.n_trans = len(self.transports)
        self.n_pois = len(self.pois)
        self.n_food = len(self.food)

        self.poi_pop_n = normalize_list([p["popularity"] for p in self.pois]) if self.pois else np.array([1.0])
        self.hotel_star_n = normalize_list([h.get("star", 0) for h in self.hotels]) if self.hotels else np.array([1.0])
        self.trans_reli_n = normalize_list([t.get("reliability", 0) for t in self.transports]) if self.transports else np.array([1.0])

    # -------------------------
    # Chromosome format:
    # (hotel_idx, transport_idx, food_idx, poi_mask_tuple)
    # -------------------------
    def random_individual(self):
        hotel_idx = random.randrange(self.n_hotels)
        trans_idx = random.randrange(self.n_trans)
        food_idx = random.randrange(self.n_food)
        mask = [0] * self.n_pois
        k = random.randint(1, min(self.max_pois, max(1, self.n_pois)))
        for i in random.sample(range(self.n_pois), k):
            mask[i] = 1
        return (hotel_idx, trans_idx, food_idx, tuple(mask))

    def decode_individual(self, ind):
        hotel_idx, trans_idx, food_idx, mask = ind
        selected = [i for i, b in enumerate(mask) if b == 1]
        return hotel_idx, trans_idx, food_idx, selected

    def order_pois(self, selected):
        # heuristic: closer first (distance_km)
        return sorted(selected, key=lambda i: self.pois[i].get("distance_km", 0.0))

    # -------------------------
    # Cost and hours estimate
    # -------------------------
    def estimate_cost(self, hotel_idx, trans_idx, food_idx, selected):
        hotel_price = self.hotels[hotel_idx].get("price_num", 0.0)
        trans_price = self.transports[trans_idx].get("price_num", 0.0)
        poi_fees = sum(self.pois[i].get("entry_fee", 0.0) for i in selected)
        food_price = self.food[food_idx].get("price_num", 250)
        food_cost = food_price * self.meals_per_day * self.days
        local_transport_total = self.local_transport_per_day * self.days
        # nights = days (assumption). If you want nights = days-1, change below.
        hotel_total = hotel_price * self.days
        subtotal = hotel_total + trans_price + food_cost + local_transport_total + poi_fees
        buffer_amt = subtotal * self.buffer_percent
        total = subtotal + buffer_amt
        return round(float(total), 2)

    def estimate_total_visit_hours(self, selected):
        total = 0.0
        for i in selected:
            dur = self.pois[i].get("duration_h", 1.0)
            km = self.pois[i].get("distance_km", 0.0)
            total += dur + estimate_travel_time_km(km)
        return total

    # -------------------------
    # Fitness function: balances POI popularity, hotel stars, transport reliability,
    # preferences, and penalties for budget/time overrun.
    # -------------------------
    def fitness(self, ind):
        hotel_idx, trans_idx, food_idx, mask = ind
        selected = [i for i, b in enumerate(mask) if b == 1]
        if not selected:
            return -1e9

        ordered = self.order_pois(selected)

        poi_score = sum(float(self.poi_pop_n[i]) for i in ordered)
        pref_bonus = 0.0
        for i in ordered:
            cat = (self.pois[i].get("Category", "") or "").lower()
            for pc in self.preferred_categories:
                if pc.lower() in cat:
                    pref_bonus += 0.35

        hotel_score = float(self.hotel_star_n[hotel_idx]) if self.hotel_star_n.size > 0 else 0.0
        trans_score = float(self.trans_reli_n[trans_idx]) if self.trans_reli_n.size > 0 else 0.0

        cost = self.estimate_cost(hotel_idx, trans_idx, food_idx, selected)
        hours = self.estimate_total_visit_hours(selected)
        time_budget = float(self.days * self.hours_per_day)

        cost_pen = 0.0
        if self.user_budget and cost > self.user_budget:
            cost_pen = -2.0 * ((cost - self.user_budget) / (self.user_budget + 1e-6))

        time_pen = 0.0
        if hours > time_budget:
            time_pen = -1.75 * ((hours - time_budget) / (time_budget + 1e-6))

        score = (poi_score * 2.0) + (hotel_score * 1.5) + (trans_score * 1.0)
        score += pref_bonus + cost_pen + time_pen
        # discourage very expensive totals slightly
        score += -0.0009 * cost

        return float(score)

    # -------------------------
    # GA operators
    # -------------------------
    def tournament_select(self, pop, k=3):
        best = None
        for _ in range(k):
            cand = random.choice(pop)
            if best is None or self.fitness(cand) > self.fitness(best):
                best = cand
        return best

    def crossover(self, a, b):
        ha, ta, fa, ma = a
        hb, tb, fb, mb = b
        # swap indices
        if random.random() < 0.5:
            ha, hb = hb, ha
        if random.random() < 0.5:
            ta, tb = tb, ta
        if random.random() < 0.5:
            fa, fb = fb, fa
        ma = list(ma)
        mb = list(mb)
        if self.n_pois > 1:
            point = random.randint(1, self.n_pois - 1)
            ma[:point], mb[:point] = mb[:point], ma[:point]
        return (ha, ta, fa, tuple(ma)), (hb, tb, fb, tuple(mb))

    def mutate(self, ind):
        hotel_idx, trans_idx, food_idx, mask = ind
        mask = list(mask)
        if random.random() < 0.12:
            hotel_idx = random.randrange(self.n_hotels)
        if random.random() < 0.12:
            trans_idx = random.randrange(self.n_trans)
        if random.random() < 0.12:
            food_idx = random.randrange(self.n_food)
        for i in range(self.n_pois):
            if random.random() < 0.06:
                mask[i] = 1 - mask[i]
        # ensure at least one poi
        if sum(mask) == 0:
            mask[random.randrange(self.n_pois)] = 1
        # limit POIs
        if sum(mask) > self.max_pois:
            drop = random.sample([i for i, v in enumerate(mask) if v == 1], sum(mask) - self.max_pois)
            for d in drop:
                mask[d] = 0
        return (hotel_idx, trans_idx, food_idx, tuple(mask))

    def init_pop(self, n=None):
        n = n or self.pop_size
        return [self.random_individual() for _ in range(n)]

    # -------------------------
    # Day-wise packing (greedy)
    # -------------------------
    def create_daywise_schedule(self, ordered_poi_indices):
        """
        Greedy pack ordered POIs into day buckets respecting hours_per_day.
        Returns list of days where each day is list of poi indices.
        """
        days = [[] for _ in range(self.days)]
        day_hours = [0.0] * self.days
        day_idx = 0

        for i in ordered_poi_indices:
            dur = self.pois[i].get("duration_h", 1.0)
            travel_h = estimate_travel_time_km(self.pois[i].get("distance_km", 0.0))
            add_h = dur + travel_h

            placed = False
            for d in range(day_idx, self.days):
                if day_hours[d] + add_h <= self.hours_per_day or len(days[d]) == 0:
                    days[d].append(i)
                    day_hours[d] += add_h
                    placed = True
                    day_idx = d
                    break
            if not placed:
                for d in range(self.days):
                    if day_hours[d] + add_h <= self.hours_per_day:
                        days[d].append(i)
                        day_hours[d] += add_h
                        placed = True
                        break
            if not placed:
                # place on the day with smallest hours (allow overflow)
                min_d = int(np.argmin(day_hours))
                days[min_d].append(i)
                day_hours[min_d] += add_h

        return days

    # -------------------------
    # Assemble detailed daywise output summary
    # -------------------------
    def assemble_daywise_output(self, h_idx, t_idx, f_idx, ordered, rank=1):
        days = self.create_daywise_schedule(ordered)
        day_rows = []
        total_poi_entry = 0.0
        for d_idx, day in enumerate(days, start=1):
            poi_names = [self.pois[i].get("Place Name", self.pois[i].get("name", f"POI{i}")) for i in day]
            poi_entry = sum(self.pois[i].get("entry_fee", 0.0) for i in day)
            total_poi_entry += poi_entry
            poi_hours = sum(self.pois[i].get("duration_h", 1.0) + estimate_travel_time_km(self.pois[i].get("distance_km", 0.0)) for i in day)

            food_choice = self.food[f_idx] if f_idx < len(self.food) else self.food[0]
            daily_food_cost = food_choice.get("price_num", 250) * self.meals_per_day
            daily_local_transport = self.local_transport_per_day
            day_cost = daily_food_cost + daily_local_transport + poi_entry

            if d_idx == 1:
                intercity = self.transports[t_idx].get("price_num", 0.0)
                day_cost += intercity
            else:
                intercity = 0.0

            day_rows.append({
                "day": d_idx,
                "poi_list": " | ".join(poi_names) if poi_names else "(no POIs)",
                "poi_entry_fees": round(poi_entry, 2),
                "poi_visit_hours": round(poi_hours, 2),
                "daily_food_cost": round(daily_food_cost, 2),
                "daily_local_transport": round(daily_local_transport, 2),
                "intercity_transport": round(intercity, 2),
                "day_cost_excluding_hotel_and_buffer": round(day_cost, 2)
            })

        hotel_total = self.hotels[h_idx].get("price_num", 0.0) * self.days
        subtotal = sum(r["day_cost_excluding_hotel_and_buffer"] for r in day_rows) + hotel_total
        buffer_amt = subtotal * self.buffer_percent
        total = round(subtotal + buffer_amt, 2)

        summary = {
            "hotel_name": self.hotels[h_idx].get("Hotel Name", self.hotels[h_idx].get("Hotel", "NA")),
            "hotel_price_per_night": self.hotels[h_idx].get("price_num", 0.0),
            "hotel_total": round(hotel_total, 2),
            "transport_name": self.transports[t_idx].get("name of transport", self.transports[t_idx].get("name", "NA")),
            "transport_price": self.transports[t_idx].get("price_num", 0.0),
            "food_sample": self.food[f_idx].get("food_item", "Meal") if f_idx < len(self.food) else self.food[0].get("food_item", "Meal"),
            "food_price_sample": self.food[f_idx].get("price_num", 0.0) if f_idx < len(self.food) else self.food[0].get("price_num", 0.0),
            "total_poi_entry": round(total_poi_entry, 2),
            "subtotal_excl_buffer": round(subtotal, 2),
            "buffer_amt": round(buffer_amt, 2),
            "total_estimated_cost": total,
            "days": day_rows
        }
        return summary

    # -------------------------
    # Evolution loop
    # -------------------------
    def evolve(self, verbose_interval=25):
        pop = self.init_pop()
        best = None
        for gen in range(self.generations):
            newpop = []
            pop_sorted = sorted(pop, key=lambda ind: self.fitness(ind), reverse=True)
            if best is None or self.fitness(pop_sorted[0]) > self.fitness(best):
                best = pop_sorted[0]

            # elitism
            elitism_count = max(1, int(0.03 * self.pop_size))  # keep a few
            newpop.extend(pop_sorted[:elitism_count])

            while len(newpop) < self.pop_size:
                if random.random() < 0.6:
                    p1 = self.tournament_select(pop)
                    p2 = self.tournament_select(pop)
                    c1, c2 = self.crossover(p1, p2)
                    if random.random() < 0.25:
                        c1 = self.mutate(c1)
                    if random.random() < 0.25:
                        c2 = self.mutate(c2)
                    newpop.extend([c1, c2])
                else:
                    p = self.tournament_select(pop)
                    if random.random() < 0.25:
                        p = self.mutate(p)
                    newpop.append(p)

            pop = newpop[:self.pop_size]

            if (gen % verbose_interval == 0) or (gen == self.generations - 1):
                h, t, f, s = self.decode_individual(best)
                print(f"[GA] gen={gen}/{self.generations-1} best_fitness={self.fitness(best):.4f} est_cost={self.estimate_cost(h,t,f,s):.2f}")

        return pop, best

    # -------------------------
    # Run and produce top_k results (rows + detailed day-wise summaries)
    # -------------------------
    def run(self, top_k=5):
        pop, best = self.evolve()
        pop_sorted = sorted(pop, key=lambda ind: self.fitness(ind), reverse=True)
        top_k = min(top_k, len(pop_sorted))
        rows = []
        detailed = []
        for rank, ind in enumerate(pop_sorted[:top_k], start=1):
            h_idx, t_idx, f_idx, mask = ind
            selected = [i for i, b in enumerate(mask) if b == 1]
            ordered = self.order_pois(selected)
            cost = self.estimate_cost(h_idx, t_idx, f_idx, selected)
            hours = self.estimate_total_visit_hours(selected)
            f_entry = self.food[f_idx] if f_idx < len(self.food) else self.food[0]
            row = {
                "rank": rank,
                "hotel_name": self.hotels[h_idx].get("Hotel Name", self.hotels[h_idx].get("Hotel", "NA")),
                "hotel_price": self.hotels[h_idx].get("price_num"),
                "hotel_star": self.hotels[h_idx].get("star"),
                "transport_name": self.transports[t_idx].get("name of transport", self.transports[t_idx].get("name", "NA")),
                "transport_price": self.transports[t_idx].get("price_num"),
                "transport_reliability": self.transports[t_idx].get("reliability"),
                "restaurant_name": f_entry.get("restaurant_name"),
                "food_item": f_entry.get("food_item"),
                "food_price": f_entry.get("price_num"),
                "selected_pois": " | ".join([self.pois[i].get("Place Name", self.pois[i].get("name", f"POI{i}")) for i in ordered]),
                "total_est_cost": cost,
                "total_est_visit_hours": hours,
                "fitness": round(self.fitness(ind), 6)
            }
            rows.append(row)
            detailed.append(self.assemble_daywise_output(h_idx, t_idx, f_idx, ordered, rank=rank))
        return rows, detailed

# -------------------------
# HTML Templates (simple, polished)
# -------------------------
INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>GA Itinerary Planner</title>
  <style>
    body{font-family:Inter,Segoe UI,Arial;margin:20px;background:#fafafa;color:#111}
    .wrap{max-width:1100px;margin:auto;background:#fff;padding:20px;border-radius:8px;box-shadow:0 6px 22px rgba(0,0,0,0.06)}
    input[type=text], input[type=number]{padding:6px 8px;border:1px solid #ddd;border-radius:5px}
    label{font-weight:600}
    .row{margin:8px 0}
    button{background:#1565c0;color:#fff;border:0;padding:8px 12px;border-radius:6px;cursor:pointer}
    .hint{color:#666;font-size:0.9em}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>GA Itinerary Planner</h1>
    <p class="hint">This single-file app runs an in-process Genetic Algorithm and returns top itineraries with day-wise schedules.</p>
    <form method="post" action="/run">
      <div class="row">
        <label>Unified JSON data path (on server):</label><br>
        <input name="json_path" size="70" value="{{ default_json }}">
        <span class="hint"> (Put your JSON on server or use path)</span>
      </div>

      <div class="row">
        <label>Budget (INR):</label>
        <input name="budget" value="{{ default_budget }}" type="number" step="1">
        &nbsp;&nbsp;<label>Days:</label>
        <input name="days" value="{{ default_days }}" type="number" step="1" min="1" max="30">
        &nbsp;&nbsp;<label>Hours/day:</label>
        <input name="hours" value="{{ default_hours }}" type="number" step="0.5">
      </div>

      <div class="row">
        <label>Population size:</label>
        <input name="pop" value="{{ default_pop }}" type="number" step="1">
        &nbsp;&nbsp;<label>Generations:</label>
        <input name="generations" value="{{ default_gen }}" type="number" step="1">
        &nbsp;&nbsp;<label>Top K to show:</label>
        <input name="topk" value="3" type="number" step="1" min="1" max="20">
      </div>

      <div class="row">
        <label>Meals/day:</label>
        <input name="meals" value="{{ default_meals }}" type="number" step="1" min="1">
        &nbsp;&nbsp;<label>Local transport/day (INR):</label>
        <input name="local_transport" value="{{ default_local_transport }}" type="number" step="1">
      </div>

      <div class="row">
        <button type="submit">Run GA</button>
        <span class="hint" style="margin-left:12px">Large pop/gen => longer run time. Keep moderate for testing.</span>
      </div>
    </form>
    <hr>
    <p class="hint">You can also POST to <code>/api/run</code> to get JSON results programmatically.</p>
  </div>
</body>
</html>
"""

RESULTS_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>GA Results</title>
  <style>
    body{font-family:Inter,Segoe UI,Arial;margin:20px;background:#f5f7fb;color:#111}
    .wrap{max-width:1100px;margin:auto}
    .card{background:#fff;padding:16px;border-radius:8px;box-shadow:0 6px 18px rgba(13, 30, 56, 0.06);margin-bottom:12px}
    h1,h2{margin:6px 0}
    pre{background:#fafafa;padding:12px;border-radius:6px;overflow:auto}
    .meta{color:#666;font-size:0.9em}
    a.button{display:inline-block;background:#1976d2;color:#fff;padding:8px 12px;border-radius:6px;text-decoration:none}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Top {{topk}} Itineraries</h1>
    <div class="meta">Parameters: budget={{budget}} | days={{days}} | hours/day={{hours}} | pop={{pop}} | gen={{gen}}</div>
    <p><a href="/" class="button">Run again</a></p>

    {% for r in rows %}
      <div class="card">
        <h2>Rank {{r.rank}} — ₹{{r.total_est_cost}} — fitness {{'%.3f'|format(r.fitness)}}</h2>
        <p><strong>Hotel:</strong> {{r.hotel_name}} (₹{{r.hotel_price}}/night) &nbsp;&nbsp;
           <strong>Transport:</strong> {{r.transport_name}} (₹{{r.transport_price}})</p>
        <p><strong>Food sample:</strong> {{r.food_item}} (₹{{r.food_price}})</p>
        <p><strong>POIs:</strong> {{r.selected_pois}}</p>
        <details>
          <summary>Day-wise breakdown & totals</summary>
          <pre>{{ details[loop.index0] | tojson(indent=2) }}</pre>
        </details>
      </div>
    {% endfor %}
  </div>
</body>
</html>
"""

# -------------------------
# Flask routes
# -------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML,
                                  default_json=DEFAULT_JSON_PATH,
                                  default_budget=DEFAULT_USER_BUDGET,
                                  default_days=DEFAULT_DAYS,
                                  default_hours=DEFAULT_HOURS_PER_DAY,
                                  default_pop=DEFAULT_POP_SIZE,
                                  default_gen=DEFAULT_GENERATIONS,
                                  default_meals=DEFAULT_MEALS_PER_DAY,
                                  default_local_transport=DEFAULT_LOCAL_TRANSPORT_PER_DAY)

@app.route("/run", methods=["POST"])
def run_web():
    # read params from form
    json_path = request.form.get("json_path") or DEFAULT_JSON_PATH
    try:
        budget = float(request.form.get("budget") or DEFAULT_USER_BUDGET)
    except:
        budget = DEFAULT_USER_BUDGET
    try:
        days = int(request.form.get("days") or DEFAULT_DAYS)
    except:
        days = DEFAULT_DAYS
    try:
        hours = float(request.form.get("hours") or DEFAULT_HOURS_PER_DAY)
    except:
        hours = DEFAULT_HOURS_PER_DAY
    try:
        pop = int(request.form.get("pop") or DEFAULT_POP_SIZE)
    except:
        pop = DEFAULT_POP_SIZE
    try:
        gen = int(request.form.get("generations") or DEFAULT_GENERATIONS)
    except:
        gen = DEFAULT_GENERATIONS
    try:
        topk = int(request.form.get("topk") or 3)
    except:
        topk = 3
    try:
        meals = int(request.form.get("meals") or DEFAULT_MEALS_PER_DAY)
    except:
        meals = DEFAULT_MEALS_PER_DAY
    try:
        local_transport = float(request.form.get("local_transport") or DEFAULT_LOCAL_TRANSPORT_PER_DAY)
    except:
        local_transport = DEFAULT_LOCAL_TRANSPORT_PER_DAY

    data = load_json_safe(json_path)

    engine = GAItineraryEngine(
        data=data,
        user_budget=budget,
        days=days,
        hours_per_day=hours,
        pop_size=pop,
        generations=gen,
        meals_per_day=meals,
        local_transport_per_day=local_transport,
        buffer_percent=DEFAULT_BUFFER_PERCENT,
        max_pois=DEFAULT_MAX_POIS,
        preferred_categories=PREFERRED_CATEGORIES_DEFAULT,
        seed=RANDOM_SEED
    )

    start = time.time()
    rows, details = engine.run(top_k=topk)
    elapsed = time.time() - start
    print(f"[WEB] GA finished in {elapsed:.2f}s (pop={pop}, gen={gen})")

    return render_template_string(RESULTS_HTML,
                                  rows=rows,
                                  details=details,
                                  budget=budget, days=days, hours=hours, pop=pop, gen=gen, topk=topk)

# -------------------------
# JSON API route
# -------------------------
@app.route("/api/run", methods=["POST"])
def api_run():
    """
    JSON API:
    POST body (json) with optional keys:
      json_path (string), budget (num), days (int), hours (num),
      pop (int), generations (int), topk (int), meals (int), local_transport (num)
    Response: JSON with fields "rows" and "details"
    """
    payload = request.get_json(silent=True) or {}
    json_path = payload.get("json_path") or DEFAULT_JSON_PATH
    budget = payload.get("budget", DEFAULT_USER_BUDGET)
    days = payload.get("days", DEFAULT_DAYS)
    hours = payload.get("hours", DEFAULT_HOURS_PER_DAY)
    pop = payload.get("pop", DEFAULT_POP_SIZE)
    gen = payload.get("generations", DEFAULT_GENERATIONS)
    topk = payload.get("topk", 3)
    meals = payload.get("meals", DEFAULT_MEALS_PER_DAY)
    local_transport = payload.get("local_transport", DEFAULT_LOCAL_TRANSPORT_PER_DAY)

    data = load_json_safe(json_path)

    engine = GAItineraryEngine(
        data=data,
        user_budget=budget,
        days=days,
        hours_per_day=hours,
        pop_size=pop,
        generations=gen,
        meals_per_day=meals,
        local_transport_per_day=local_transport,
        buffer_percent=DEFAULT_BUFFER_PERCENT,
        max_pois=DEFAULT_MAX_POIS,
        preferred_categories=PREFERRED_CATEGORIES_DEFAULT,
        seed=RANDOM_SEED
    )

    start = time.time()
    rows, details = engine.run(top_k=topk)
    elapsed = time.time() - start
    response = {
        "meta": {
            "pop": pop,
            "generations": gen,
            "elapsed_seconds": round(elapsed, 2),
            "rows_returned": len(rows),
            "days": days,
            "hours_per_day": hours,
        },
        "rows": rows,
        "details": details
    }
    return jsonify(response)

# -------------------------
# Run app
# -------------------------
if __name__ == "__main__":
    print("Starting GA Itinerary Flask single-file app.")
    print("Tip: place your Unified.json at the path in DEFAULT_JSON_PATH or pass a json_path to the form/API.")
    app.run(debug=True)
