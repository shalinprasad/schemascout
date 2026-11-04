"""Build the synthetic 300+ table ERP SQLite database and its data dictionary.

Deterministic: the same seed always gives the same file. Core tables get coherent
business data (orders -> shipments -> invoices -> payments); aux and look-alike tables
get generic rows so every table has sample values.
"""

from __future__ import annotations

import json
import random
import sqlite3
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

from schemascout.catalog.erp_schema import AUX, CORE, TableSpec, all_specs, lookalike_specs

RPT_DT = date(2026, 6, 30)  # reporting ("as of") date, also stored in sys_ctrl
START_DT = date(2023, 1, 1)


def _d(x: date) -> str:
    return x.isoformat()


def _rand_date(rng: random.Random, a: date, b: date) -> date:
    return a + timedelta(days=rng.randint(0, (b - a).days))


class ERPGenerator:
    """Create the ERP database at `path` (overwrites) and write the data dictionary."""

    def __init__(self, n_customers: int = 2000, n_orders: int = 20000, n_items: int = 1500) -> None:
        self.n_customers = n_customers
        self.n_orders = n_orders
        self.n_items = n_items

    # ------------------------------------------------------------------ public
    def build(self, path: str | Path, seed: int, dictionary_path: str | Path | None = None) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        rng = random.Random(seed)
        fake = Faker("en_US")
        fake.seed_instance(seed)

        conn = sqlite3.connect(path)
        conn.execute("PRAGMA foreign_keys = OFF")  # FKs are declared for metadata only
        specs = all_specs()
        for spec in specs:
            conn.execute(_ddl(spec))

        core_rows = self._core_rows(rng, fake)
        for spec in CORE:
            _insert(conn, spec, core_rows.get(spec.name, []))
        conn.commit()

        for spec in _topo(AUX):
            _insert(conn, spec, _generic_rows(conn, spec, rng, fake))
        for spec, src, kind in lookalike_specs():
            _insert(conn, spec, _lookalike_rows(conn, spec, src, kind, rng))
        conn.commit()
        conn.execute("VACUUM")
        conn.close()

        dictionary = {
            s.name: {
                "description": s.desc,
                "module": s.module,
                "columns": {c.name: c.desc for c in s.cols},
            }
            for s in specs
        }
        if dictionary_path is not None:
            Path(dictionary_path).write_text(json.dumps(dictionary, indent=1))
        return {"tables": len(specs), "path": str(path)}

    # ------------------------------------------------------------------ core data
    def _core_rows(self, rng: random.Random, fake: Faker) -> dict[str, list[tuple]]:  # noqa: C901
        R: dict[str, list[tuple]] = defaultdict(list)  # noqa: N806
        states = [
            "IL",
            "OH",
            "TX",
            "CA",
            "PA",
            "NY",
            "GA",
            "MI",
            "IN",
            "WI",
            "MN",
            "MO",
            "FL",
            "NC",
            "AZ",
        ]

        R["sys_ctrl"] = [
            ("RPT_DT", _d(RPT_DT)),
            ("CO_NM", "Midwest Industrial Supply"),
            ("FISC_YR_START", "07-01"),
            ("BASE_CURR", "USD"),
        ]
        regions = [
            ("NE", "Northeast"),
            ("SE", "Southeast"),
            ("MW", "Midwest"),
            ("SW", "Southwest"),
            ("W", "West"),
        ]
        R["region_mst"] = regions
        terrs = []
        for i in range(20):
            reg = regions[i % 5][0]
            terrs.append(
                (
                    f"T{i + 1:02d}",
                    f"{regions[i % 5][1]} {['North', 'South', 'East', 'West'][i // 5]}",
                    reg,
                )
            )
        R["terr_mst"] = terrs
        terms = [
            ("N30", "Net 30", 30, 0, 0.0),
            ("N45", "Net 45", 45, 0, 0.0),
            ("N60", "Net 60", 60, 0, 0.0),
            ("2N10", "2% 10 Net 30", 30, 10, 2.0),
            ("COD", "Cash on delivery", 0, 0, 0.0),
        ]
        R["pmt_terms"] = terms
        net_days = {t[0]: t[2] for t in terms}
        tiers = [
            ("PLT", "Platinum", 8.0),
            ("GLD", "Gold", 5.0),
            ("SLV", "Silver", 3.0),
            ("BRZ", "Bronze", 0.0),
        ]
        R["cust_tier"] = tiers
        tier_disc = {t[0]: t[2] for t in tiers}
        depts = [
            ("SLS", "Sales"),
            ("OPS", "Operations"),
            ("FIN", "Finance"),
            ("SVC", "Field Service"),
            ("PUR", "Purchasing"),
            ("WHS", "Warehouse"),
            ("HR", "Human Resources"),
        ]
        R["dept_mst"] = depts

        # employees: 30 sales, 15 service techs, 6 buyers, rest mixed
        emps = []
        dept_of = (
            ["SLS"] * 30
            + ["SVC"] * 15
            + ["PUR"] * 6
            + ["OPS"] * 25
            + ["FIN"] * 15
            + ["WHS"] * 24
            + ["HR"] * 5
        )
        mgr_of_dept: dict[str, int] = {}
        for i, dept in enumerate(dept_of, start=1):
            mgr = mgr_of_dept.setdefault(dept, i)
            stat = "T" if rng.random() < 0.06 and mgr != i else "A"
            emps.append(
                (
                    i,
                    fake.first_name(),
                    fake.last_name(),
                    dept,
                    _d(_rand_date(rng, date(2008, 1, 1), date(2026, 3, 1))),
                    None if mgr == i else mgr,
                    stat,
                )
            )
        R["emp_mst"] = emps
        sales_emps = [e[0] for e in emps if e[3] == "SLS"]
        techs = [e[0] for e in emps if e[3] == "SVC"]
        buyers = [e[0] for e in emps if e[3] == "PUR"]

        R["comm_plan"] = [
            ("STD", "Standard plan", 3.0, 4.5, 1.0),
            ("SR", "Senior plan", 4.0, 6.0, 1.0),
            ("NEW", "New-hire plan", 2.0, 3.0, 1.2),
        ]
        reps = []
        for i, emp_id in enumerate(sales_emps[:25], start=1):
            plan = rng.choices(["STD", "SR", "NEW"], [0.6, 0.25, 0.15])[0]
            reps.append((i, emp_id, float(rng.randrange(400_000, 1_600_000, 50_000)), plan))
        R["sls_rep"] = reps
        rep_ids = [r[0] for r in reps]
        reps_of_terr: dict[str, list[int]] = defaultdict(list)
        for i, t in enumerate(terrs):
            reps_of_terr[t[0]].append(rep_ids[i % 25])
            if rng.random() < 0.3:
                other = rng.choice(rep_ids)
                if other not in reps_of_terr[t[0]]:
                    reps_of_terr[t[0]].append(other)
        for r in rep_ids[20:]:  # reps 21-25 get a territory too
            t = rng.choice(terrs)[0]
            if r not in reps_of_terr[t]:
                reps_of_terr[t].append(r)
        R["rep_terr_xref"] = sorted({(r, t) for t, rs in reps_of_terr.items() for r in rs})

        # ---- customers
        custs, cust_info = [], {}
        for cid in range(1, self.n_customers + 1):
            tier = rng.choices(["PLT", "GLD", "SLV", "BRZ"], [0.08, 0.22, 0.35, 0.35])[0]
            open_dt = _rand_date(rng, date(2012, 1, 1), date(2026, 6, 15))
            lmt = {"PLT": 250_000, "GLD": 100_000, "SLV": 50_000, "BRZ": 20_000}[tier]
            lmt = float(round(lmt * rng.uniform(0.4, 1.2), -3))
            terr = rng.choice(terrs)[0]
            terms_cd = rng.choices([t[0] for t in terms], [0.6, 0.15, 0.05, 0.15, 0.05])[0]
            stat = rng.choices(["A", "I", "H"], [0.86, 0.09, 0.05])[0]
            st = rng.choice(states)
            custs.append(
                (
                    cid,
                    fake.unique.company(),
                    tier,
                    _d(open_dt),
                    lmt,
                    terr,
                    terms_cd,
                    stat,
                    fake.city(),
                    st,
                )
            )
            # some customers go quiet (dormant) after a date
            active_until = (
                RPT_DT
                if rng.random() > 0.14
                else _rand_date(rng, date(2023, 6, 1), date(2025, 5, 31))
            )
            weight = rng.paretovariate(1.6)
            cust_info[cid] = {
                "tier": tier,
                "open": open_dt,
                "terr": terr,
                "terms": terms_cd,
                "until": active_until,
                "w": weight,
                "stat": stat,
                "lmt": lmt,
            }
        R["cust_mst"] = custs

        addr_id = cntct_id = 0
        for cid in cust_info:
            for typ in ["B", "S"] if rng.random() < 0.7 else ["B"]:
                addr_id += 1
                R["cust_addr"].append(
                    (
                        addr_id,
                        cid,
                        typ,
                        fake.street_address(),
                        fake.city(),
                        rng.choice(states),
                        fake.zipcode(),
                    )
                )
            for _ in range(rng.randint(1, 3)):
                cntct_id += 1
                R["cust_cntct"].append(
                    (
                        cntct_id,
                        cid,
                        fake.first_name(),
                        fake.last_name(),
                        fake.email(),
                        rng.choice(["AP", "BUY", "OWN"]),
                    )
                )
        hid = 0
        for cid, ci in cust_info.items():
            if rng.random() < 0.6:
                hid += 1
                R["cust_crdt_hist"].append(
                    (
                        hid,
                        cid,
                        _d(_rand_date(rng, ci["open"], RPT_DT)),
                        ci["lmt"],
                        rng.choice(["jsmith", "mlee", "akumar", "batch"]),
                    )
                )
        hold_id = 0
        for cid, ci in cust_info.items():
            if ci["stat"] == "H" or rng.random() < 0.04:
                hold_id += 1
                hdt = _rand_date(rng, date(2024, 1, 1), RPT_DT)
                active = ci["stat"] == "H"
                rel = None if active else _d(min(hdt + timedelta(days=rng.randint(2, 60)), RPT_DT))
                R["cust_hold"].append(
                    (hold_id, cid, rng.choice(["CR", "CR", "DOC", "MAN"]), _d(hdt), rel)
                )
        R["cust_grp"] = [
            ("BG1", "Affiliated Distributors buying group"),
            ("BG2", "IMARK buying group"),
            ("MRO", "MRO / plant maintenance"),
            ("CON", "Contractors"),
            ("OEM", "OEM manufacturers"),
            ("GOV", "Government and municipal"),
            ("EDU", "Schools and universities"),
            ("HC", "Healthcare facilities"),
        ]
        for cid in cust_info:
            if rng.random() < 0.35:
                for g in rng.sample([g[0] for g in R["cust_grp"]], rng.randint(1, 2)):
                    R["cust_grp_xref"].append((cid, g))

        primary_rep = {}
        for cid, ci in cust_info.items():
            rep = rng.choice(reps_of_terr[ci["terr"]])
            primary_rep[cid] = rep
            eff = _d(max(ci["open"], date(2019, 1, 1)))
            if rng.random() < 0.15:
                second = rng.choice([r for r in rep_ids if r != rep])
                R["cust_rep_xref"] += [(cid, rep, 50.0, eff), (cid, second, 50.0, eff)]
            else:
                R["cust_rep_xref"].append((cid, rep, 100.0, eff))

        # ---- inventory
        R["whse_mst"] = [
            ("CHI", "Chicago DC", "Chicago", "IL"),
            ("CLE", "Cleveland", "Cleveland", "OH"),
            ("DAL", "Dallas", "Dallas", "TX"),
            ("ATL", "Atlanta", "Atlanta", "GA"),
            ("PHX", "Phoenix", "Phoenix", "AZ"),
            ("MSP", "Minneapolis", "Minneapolis", "MN"),
        ]
        whses = [w[0] for w in R["whse_mst"]]
        groups = {
            "FAS": (
                "Fasteners",
                ["Hex Bolt", "Lag Screw", "Machine Screw", "Washer", "Hex Nut", "Anchor"],
            ),
            "VAL": ("Valves", ["Ball Valve", "Gate Valve", "Check Valve", "Butterfly Valve"]),
            "PIP": ("Pipe and fittings", ["Elbow", "Tee", "Coupling", "Nipple", "Union"]),
            "ELE": ("Electrical", ["Wire Nut", "Conduit", "Breaker", "Junction Box", "Cord"]),
            "SAF": (
                "Safety",
                ["Safety Glasses", "Hard Hat", "Nitrile Gloves", "Ear Plugs", "Vest"],
            ),
            "TOO": (
                "Hand and power tools",
                ["Wrench", "Drill Bit", "Hammer", "Socket Set", "Pliers"],
            ),
            "HVA": ("HVAC", ["Air Filter", "Thermostat", "Blower Motor", "Duct Tape"]),
            "PLU": ("Plumbing", ["Faucet", "P-Trap", "Flush Valve", "Supply Line"]),
            "ABR": ("Abrasives", ["Grinding Wheel", "Sanding Disc", "Flap Disc"]),
            "ADH": ("Adhesives and sealants", ["Epoxy", "Silicone Sealant", "Thread Locker"]),
            "BRG": ("Bearings", ["Ball Bearing", "Roller Bearing", "Pillow Block"]),
            "HYD": ("Hydraulics", ["Hydraulic Hose", "Quick Coupler", "Hydraulic Pump"]),
            "PNE": ("Pneumatics", ["Air Cylinder", "Solenoid Valve", "Air Fitting"]),
            "JAN": ("Janitorial", ["Trash Liner", "Floor Cleaner", "Paper Towel", "Mop Head"]),
            "PKG": ("Packaging", ["Stretch Wrap", "Carton", "Packing Tape", "Bubble Roll"]),
        }
        R["prod_grp"] = [(k, v[0]) for k, v in groups.items()]
        R["uom_mst"] = [
            ("EA", "Each"),
            ("BX", "Box"),
            ("CS", "Case"),
            ("FT", "Foot"),
            ("LB", "Pound"),
        ]
        items, item_info = [], {}
        sizes = [
            '1/4"',
            '3/8"',
            '1/2"',
            '3/4"',
            '1"',
            "Small",
            "Medium",
            "Large",
            "XL",
            "10 pk",
            "50 pk",
        ]
        for iid in range(1, self.n_items + 1):
            g = rng.choice(list(groups))
            noun, size = rng.choice(groups[g][1]), rng.choice(sizes)
            material = rng.choice(["SS", "Zinc", "Brass", "Steel", "Nylon", "Std"])
            desc = f"{noun} {size} {material}"
            cost = round(min(rng.lognormvariate(2.3, 1.1), 900), 2)
            prc = round(cost * rng.uniform(1.3, 1.8), 2)
            abc = rng.choices(["A", "B", "C"], [0.15, 0.3, 0.55])[0]
            stat = "D" if rng.random() < 0.08 else "A"
            items.append(
                (
                    iid,
                    f"{g}-{10000 + iid}",
                    desc,
                    g,
                    rng.choice(["EA", "EA", "BX", "CS", "FT", "LB"]),
                    cost,
                    prc,
                    abc,
                    stat,
                )
            )
            item_info[iid] = {"g": g, "cost": cost, "prc": prc, "abc": abc, "stat": stat}
        R["inv_mst"] = items
        item_w = [{"A": 8.0, "B": 3.0, "C": 1.0}[item_info[i]["abc"]] for i in item_info]
        item_ids = list(item_info)
        for iid in item_ids:
            for w in rng.sample(whses, rng.randint(2, 4)):
                rp = rng.randint(10, 300)
                oh = max(0, int(rng.gauss(rp * 1.6, rp)))
                alloc = rng.randint(0, max(0, oh // 3))
                R["inv_loc"].append((iid, w, oh, alloc, rp, rp * rng.randint(2, 4)))

        # ---- purchasing
        vends = []
        for vid in range(1, 151):
            vends.append(
                (
                    vid,
                    fake.unique.company() + " Supply",
                    rng.choice(["N30", "N45", "N60", "2N10"]),
                    rng.randint(3, 45),
                    "I" if rng.random() < 0.07 else "A",
                    rng.choice(states),
                )
            )
        R["vend_mst"] = vends
        lead = {v[0]: v[3] for v in vends}
        items_of_vend: dict[int, list[int]] = defaultdict(list)
        for iid in item_ids:
            for n, vid in enumerate(rng.sample(range(1, 151), rng.randint(1, 3))):
                R["item_vend_xref"].append(
                    (
                        iid,
                        vid,
                        f"V{vid}-{rng.randint(1000, 99999)}",
                        "Y" if n == 0 else "N",
                        round(item_info[iid]["cost"] * rng.uniform(0.85, 1.1), 2),
                    )
                )
                items_of_vend[vid].append(iid)

        # ---- pricing
        dsid = 0
        for g in groups:
            for tier, base in tier_disc.items():
                dsid += 1
                R["disc_sched"].append((dsid, g, tier, 1, base))
                dsid += 1
                R["disc_sched"].append((dsid, g, tier, 50, base + 2.0))

        # ---- sales orders, shipments, invoices, payments
        R["carrier_mst"] = [
            ("UPSG", "UPS Ground", "GND"),
            ("UPS2", "UPS 2nd Day", "2DAY"),
            ("FDXG", "FedEx Ground", "GND"),
            ("ODFL", "Old Dominion LTL", "LTL"),
            ("WILL", "Customer pickup", "PICKUP"),
        ]
        carriers = [c[0] for c in R["carrier_mst"]]
        cust_ids = list(cust_info)
        cust_w = [cust_info[c]["w"] for c in cust_ids]
        so_lines: dict[int, list[list]] = {}
        orders = []
        for so_id in range(1, self.n_orders + 1):
            ord_dt = _rand_date(rng, START_DT, RPT_DT)
            while True:
                cid = rng.choices(cust_ids, cust_w)[0]
                ci = cust_info[cid]
                if ci["open"] <= ord_dt <= ci["until"]:
                    break
                ord_dt = _rand_date(rng, START_DT, RPT_DT)
            age = (RPT_DT - ord_dt).days
            if age < 21:
                stat = rng.choices(["O", "C", "H", "X"], [0.6, 0.33, 0.04, 0.03])[0]
            else:
                stat = rng.choices(["C", "O", "X", "H"], [0.91, 0.02, 0.05, 0.02])[0]
            lines = []
            for ln in range(1, rng.choices([1, 2, 3, 4, 5], [0.3, 0.25, 0.2, 0.15, 0.1])[0] + 1):
                iid = rng.choices(item_ids, item_w)[0]
                qty = rng.choice([1, 2, 5, 10, 12, 20, 25, 50, 100])
                disc = tier_disc[ci["tier"]] + (2.0 if qty >= 50 else 0.0)
                prc = round(item_info[iid]["prc"] * (1 - disc / 100), 2)
                if stat == "X":
                    shp = 0
                elif stat == "C":
                    shp = (
                        qty if rng.random() > 0.06 else rng.randint(0, qty - 1) if qty > 1 else qty
                    )
                else:
                    shp = 0 if rng.random() < 0.7 else rng.randint(0, qty)
                lines.append([so_id, ln, iid, qty, shp, prc, disc])
            so_lines[so_id] = lines
            tot = round(sum(x[3] * x[5] for x in lines), 2)
            req = ord_dt + timedelta(days=rng.randint(2, 14))
            orders.append(
                [
                    so_id,
                    cid,
                    _d(ord_dt),
                    _d(req),
                    primary_rep[cid],
                    rng.choice(whses),
                    stat,
                    f"PO{rng.randint(10000, 999999)}",
                    tot,
                ]
            )
        R["so_hdr"] = [tuple(o) for o in orders]
        R["so_line"] = [tuple(x) for so in so_lines.values() for x in so]

        shp_id = inv_id = pmt_id = txn_id = 0
        invoices = []
        for o in orders:
            so_id, cid, ord_dt = o[0], o[1], date.fromisoformat(o[2])
            shipped = [x for x in so_lines[so_id] if x[4] > 0]
            if not shipped:
                continue
            shp_id += 1
            req = date.fromisoformat(o[3])
            ship_dt = ord_dt + timedelta(
                days=rng.randint(1, 6) if rng.random() < 0.8 else rng.randint(7, 20)
            )
            ship_dt = min(ship_dt, RPT_DT)
            # Free freight over $1000 (the freight rule); ~3% of big orders break it.
            free = o[8] > 1000 and rng.random() > 0.03
            frt = 0.0 if free else round(rng.uniform(12, 160), 2)
            carrier = rng.choices(carriers, [0.4, 0.1, 0.25, 0.15, 0.1])[0]
            R["shp_hdr"].append(
                (
                    shp_id,
                    so_id,
                    _d(ship_dt),
                    carrier,
                    f"1Z{rng.randint(10**9, 10**10 - 1)}" if carrier != "WILL" else None,
                    0.0 if carrier == "WILL" else frt,
                )
            )
            for x in shipped:
                R["shp_line"].append((shp_id, so_id, x[1], x[4]))
                txn_id += 1
                R["inv_txn"].append((txn_id, x[2], o[5], "I", -x[4], _d(ship_dt), f"SO{so_id}"))
            # invoice on ship date
            inv_id += 1
            ci = cust_info[cid]
            due = ship_dt + timedelta(days=net_days[ci["terms"]])
            amt = round(sum(x[4] * x[5] for x in shipped), 2)
            for n, x in enumerate(shipped, start=1):
                R["ar_inv_line"].append((inv_id, n, x[2], x[4], round(x[4] * x[5], 2)))
            invoices.append(
                {"id": inv_id, "cid": cid, "so": so_id, "inv_dt": ship_dt, "due": due, "amt": amt}
            )

        # payments: most invoices are paid; recent ones and slow payers stay open
        slow = {c for c in cust_ids if rng.random() < 0.12}
        for inv in invoices:
            inv_dt, due, amt = inv["inv_dt"], inv["due"], inv["amt"]
            void = rng.random() < 0.01
            p_open = 0.85 if due >= RPT_DT else (0.35 if inv["cid"] in slow else 0.012)
            if (RPT_DT - due).days > 200 and inv["cid"] in slow:
                p_open = 0.15
            if void:
                bal, stat = 0.0, "V"
            elif rng.random() < p_open:
                partial = rng.random() < 0.15
                bal = round(amt * rng.uniform(0.2, 0.8), 2) if partial else amt
                stat = "O"
                if partial:
                    pmt_id += 1
                    pdt = min(inv_dt + timedelta(days=rng.randint(5, 40)), RPT_DT)
                    R["ar_pmt"].append(
                        (
                            pmt_id,
                            inv["cid"],
                            _d(pdt),
                            round(amt - bal, 2),
                            rng.choice(["CHK", "ACH"]),
                        )
                    )
                    R["ar_pmt_appl"].append((pmt_id, inv["id"], round(amt - bal, 2)))
            else:
                bal, stat = 0.0, "P"
                late = rng.randint(-10, 25) if inv["cid"] not in slow else rng.randint(5, 80)
                pdt = min(max(due + timedelta(days=late), inv_dt), RPT_DT)
                pmt_id += 1
                R["ar_pmt"].append(
                    (
                        pmt_id,
                        inv["cid"],
                        _d(pdt),
                        amt,
                        rng.choices(["CHK", "ACH", "CC", "WIRE"], [0.4, 0.4, 0.15, 0.05])[0],
                    )
                )
                R["ar_pmt_appl"].append((pmt_id, inv["id"], amt))
            inv["bal"], inv["stat"] = bal, stat
            R["ar_inv_hdr"].append(
                (inv["id"], inv["cid"], inv["so"], _d(inv_dt), _d(due), amt, bal, stat)
            )

        ext_id = 0
        for inv in rng.sample(invoices, min(300, len(invoices))):
            ext_id += 1
            req = min(inv["due"] - timedelta(days=rng.randint(0, 10)), RPT_DT)
            req = max(req, inv["inv_dt"])
            R["ar_pmt_ext"].append(
                (
                    ext_id,
                    inv["id"],
                    _d(req),
                    _d(inv["due"] + timedelta(days=rng.choice([15, 30, 45]))),
                    rng.choices(["Y", "N", "P"], [0.6, 0.25, 0.15])[0],
                )
            )

        # ---- returns
        R["rma_rsn"] = [
            ("DAM", "Damaged in transit"),
            ("WRG", "Wrong item shipped"),
            ("DEF", "Defective"),
            ("NOWANT", "Customer no longer needs"),
            ("OVR", "Over-shipped"),
        ]
        inv_lines_by_inv: dict[int, list[tuple]] = defaultdict(list)
        for ln in R["ar_inv_line"]:
            inv_lines_by_inv[ln[0]].append(ln)
        rma_id = 0
        for inv in (lambda pool: rng.sample(pool, min(650, len(pool))))(
            [i for i in invoices if i["stat"] != "V"]
        ):
            rdt = inv["inv_dt"] + timedelta(
                days=rng.choice([rng.randint(1, 30)] * 3 + [rng.randint(31, 120)])
            )
            if rdt > RPT_DT:
                continue
            rma_id += 1
            R["rma_hdr"].append(
                (
                    rma_id,
                    inv["cid"],
                    inv["id"],
                    _d(rdt),
                    rng.choices([r[0] for r in R["rma_rsn"]], [0.25, 0.2, 0.25, 0.2, 0.1])[0],
                    rng.choices(["O", "R", "C", "X"], [0.1, 0.15, 0.65, 0.1])[0],
                )
            )
            for n, ln in enumerate(rng.sample(inv_lines_by_inv[inv["id"]], 1), start=1):
                q = rng.randint(1, ln[3])
                R["rma_line"].append((rma_id, n, ln[2], q, round(ln[4] / ln[3] * q, 2)))

        # ---- purchase orders + receipts
        for po_id in range(1, 3201):
            vid = rng.randint(1, 150)
            while not items_of_vend[vid]:
                vid = rng.randint(1, 150)
            po_dt = _rand_date(rng, START_DT, RPT_DT)
            exp = po_dt + timedelta(days=lead[vid])
            stat = (
                "R"
                if exp < RPT_DT - timedelta(days=10) and rng.random() > 0.06
                else rng.choice(["O", "O", "X"])
            )
            whse = rng.choice(whses)
            R["po_hdr"].append((po_id, vid, _d(po_dt), _d(exp), whse, rng.choice(buyers), stat))
            for ln, iid in enumerate(
                rng.sample(items_of_vend[vid], min(len(items_of_vend[vid]), rng.randint(1, 4))), 1
            ):
                qty = rng.choice([10, 25, 50, 100, 200, 500])
                rcv = qty if stat == "R" else (0 if stat == "X" else rng.choice([0, 0, qty // 2]))
                cost = round(item_info[iid]["cost"] * rng.uniform(0.85, 1.05), 2)
                R["po_line"].append((po_id, ln, iid, qty, rcv, cost))
                if rcv:
                    txn_id += 1
                    R["inv_txn"].append(
                        (txn_id, iid, whse, "R", rcv, _d(min(exp, RPT_DT)), f"PO{po_id}")
                    )
        for _ in range(1500):
            txn_id += 1
            R["inv_txn"].append(
                (
                    txn_id,
                    rng.choice(item_ids),
                    rng.choice(whses),
                    "A",
                    rng.choice([-5, -2, -1, 1, 2, 3, 10]),
                    _d(_rand_date(rng, START_DT, RPT_DT)),
                    "ADJ",
                )
            )

        # ---- general ledger (fiscal year starts July 1; FY2027 = Jul 2026 - Jun 2027)
        R["gl_acct"] = [
            ("1000", "Cash", "A"),
            ("1100", "Accounts receivable", "A"),
            ("1200", "Inventory", "A"),
            ("1500", "Equipment", "A"),
            ("2000", "Accounts payable", "L"),
            ("2100", "Accrued payroll", "L"),
            ("2200", "Sales tax payable", "L"),
            ("3000", "Retained earnings", "Q"),
            ("4000", "Product sales", "R"),
            ("4100", "Service revenue", "R"),
            ("4200", "Freight revenue", "R"),
            ("4900", "Sales returns and allowances", "R"),
            ("5000", "Cost of goods sold", "E"),
            ("6000", "Salaries", "E"),
            ("6100", "Commissions", "E"),
            ("6200", "Rent", "E"),
            ("6300", "Utilities", "E"),
            ("6400", "Freight out", "E"),
            ("6500", "Bad debt expense", "E"),
            ("6600", "Travel", "E"),
        ]
        per_id = 0
        periods = []
        for fy in range(2023, 2028):
            for p in range(1, 13):
                per_id += 1
                m = (p + 6 - 1) % 12 + 1
                y = fy - 1 if m >= 7 else fy
                start = date(y, m, 1)
                end = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
                periods.append((per_id, fy, p, _d(start), _d(end), "Y" if end < RPT_DT else "N"))
        R["gl_period"] = periods
        jid = 0
        for per in periods:
            if date.fromisoformat(per[3]) > RPT_DT:
                continue
            for _ in range(rng.randint(15, 30)):
                jid += 1
                src = rng.choice(["AR", "AP", "INV", "MAN"])
                R["gl_jrnl_hdr"].append(
                    (
                        jid,
                        per[0],
                        _d(
                            _rand_date(
                                rng,
                                date.fromisoformat(per[3]),
                                min(date.fromisoformat(per[4]), RPT_DT),
                            )
                        ),
                        src,
                        f"{src} batch {jid}",
                    )
                )
                amt = round(rng.uniform(100, 50000), 2)
                dr, cr = rng.sample([a[0] for a in R["gl_acct"]], 2)
                R["gl_jrnl_line"] += [(jid, 1, dr, amt, 0.0), (jid, 2, cr, 0.0, amt)]

        # ---- field service
        for cid in rng.sample(cust_ids, min(320, len(cust_ids))):
            start = _rand_date(rng, date(2022, 1, 1), date(2026, 5, 1))
            R["svc_contract"].append(
                (
                    len(R["svc_contract"]) + 1,
                    cid,
                    _d(start),
                    _d(start + timedelta(days=365 * rng.randint(1, 3))),
                    rng.choices(["BAS", "STD", "PRM"], [0.4, 0.4, 0.2])[0],
                )
            )
        lab_id = 0
        for sid in range(1, 1601):
            odt = _rand_date(rng, START_DT, RPT_DT)
            prio = rng.choices([1, 2, 3], [0.2, 0.6, 0.2])[0]
            open_ = (RPT_DT - odt).days < 20 and rng.random() < 0.5
            cdt = (
                None
                if open_
                else _d(
                    min(odt + timedelta(days=rng.randint(0, {1: 4, 2: 10, 3: 20}[prio])), RPT_DT)
                )
            )
            tech = rng.choice(techs)
            R["svc_ord"].append(
                (
                    sid,
                    rng.choice(cust_ids),
                    rng.choice(item_ids),
                    _d(odt),
                    cdt,
                    tech,
                    prio,
                    "O" if cdt is None else "C",
                )
            )
            for _ in range(rng.randint(1, 3)):
                lab_id += 1
                R["svc_labor"].append(
                    (
                        lab_id,
                        sid,
                        tech,
                        _d(odt + timedelta(days=rng.randint(0, 3))),
                        round(rng.choice([0.5, 1, 1.5, 2, 3, 4, 6]), 1),
                    )
                )
        return R


# ---------------------------------------------------------------------- helpers
def _ddl(spec: TableSpec) -> str:
    parts = [f"{c.name} {c.type}" for c in spec.cols]
    if spec.pk:
        parts.append(f"PRIMARY KEY ({', '.join(spec.pk)})")
    for c in spec.cols:
        if c.fk and c.declared:
            t, col = c.fk.split(".")
            parts.append(f"FOREIGN KEY ({c.name}) REFERENCES {t}({col})")
    return f"CREATE TABLE {spec.name} ({', '.join(parts)})"


def _insert(conn: sqlite3.Connection, spec: TableSpec, rows: list[tuple]) -> None:
    if rows:
        marks = ", ".join("?" * len(spec.cols))
        conn.executemany(f"INSERT OR IGNORE INTO {spec.name} VALUES ({marks})", rows)


def _topo(specs: list[TableSpec]) -> list[TableSpec]:
    """Order aux tables so parents (referenced aux tables) are filled first."""
    by_name = {s.name: s for s in specs}
    done: list[TableSpec] = []
    seen: set[str] = set()

    def visit(s: TableSpec) -> None:
        if s.name in seen:
            return
        seen.add(s.name)
        for c in s.cols:
            if c.fk and c.fk.split(".")[0] in by_name:
                visit(by_name[c.fk.split(".")[0]])
        done.append(s)

    for s in specs:
        visit(s)
    return done


def _generic_rows(
    conn: sqlite3.Connection, spec: TableSpec, rng: random.Random, fake: Faker
) -> list[tuple]:
    """Plausible filler rows: FKs sample real parent keys, other columns by name."""
    parents = {}
    for c in spec.cols:
        if c.fk:
            t, col = c.fk.split(".")
            vals = [r[0] for r in conn.execute(f"SELECT {col} FROM {t} LIMIT 5000")]
            parents[c.name] = vals or [None]
    rows = []
    for i in range(1, spec.rows + 1):
        row = []
        for j, c in enumerate(spec.cols):
            if c.name in parents:
                row.append(rng.choice(parents[c.name]))
            elif j == 0 and spec.pk and c.type == "INTEGER":
                row.append(i)
            elif j == 0 and spec.pk:
                row.append(f"{spec.name.split('_')[-1][:3].upper()}{i:02d}")
            else:
                row.append(_value(c.name, c.type, rng, fake))
        rows.append(tuple(row))
    return rows


def _value(name: str, type_: str, rng: random.Random, fake: Faker) -> object:
    n = name.lower()
    if n.endswith("_dt"):
        return _d(_rand_date(rng, START_DT, RPT_DT))
    if type_ == "INTEGER":
        return rng.randint(1, 500)
    if type_ == "REAL":
        return round(rng.uniform(1, 5000), 2)
    if n.endswith(("_nm", "_desc")):
        return fake.catch_phrase()
    if n.endswith("_txt") or n.endswith("_msg"):
        return fake.sentence(nb_words=6)
    if "email" in n or n == "to_addr":
        return fake.email()
    if n == "city":
        return fake.city()
    if n == "st_cd":
        return fake.state_abbr()
    if n.endswith("_url"):
        return fake.url()
    return rng.choice(["A", "B", "C", "X1", "Y2", "STD", "ALT"])


def _lookalike_rows(
    conn: sqlite3.Connection, spec: TableSpec, src: str, kind: str, rng: random.Random
) -> list[tuple]:
    """Copy a slice of the source table (audit tables get extra audit columns)."""
    n = {"bak": 400, "stg": 150, "tmp": 40, "archive": 300, "audit": 120}[kind]
    src_rows = conn.execute(f"SELECT * FROM {src} ORDER BY rowid LIMIT {n * 3}").fetchall()
    picked = rng.sample(src_rows, min(n, len(src_rows)))
    if kind == "archive":
        year = int(spec.name.rsplit("_", 1)[1])
        picked = [tuple(_shift_year(v, year) for v in r) for r in picked]
    if kind == "audit":
        return [
            (
                i,
                _d(_rand_date(rng, START_DT, RPT_DT)),
                rng.choice(["jsmith", "mlee", "batch"]),
                rng.choice(["I", "U", "U", "D"]),
                *r,
            )
            for i, r in enumerate(picked, start=1)
        ]
    return picked


def _shift_year(v: object, year: int) -> object:
    """Move ISO dates into the archive year so archive tables look historical."""
    if isinstance(v, str) and len(v) == 10 and v[4] == "-" and v[:4].isdigit():
        return f"{year}{v[4:]}" if v[5:] != "02-29" else f"{year}-02-28"
    return v
