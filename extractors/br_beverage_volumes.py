"""
Extractor for Brazilian beer and soft-drink market volumes (IBGE / SIDRA).

Annual product-level volumes from the SIDRA API (apisidra.ibge.gov.br):

BR_BEVERAGES_VOLUME_ANNUAL -- PIA-Produto (Pesquisa Industrial Anual - Produto),
   product-level quantity produced and sold, in million litres, 2005 onward:
     * t5806  Prodlist 2013, years 2005-2013
     * t7752  Prodlists 2016/2019/2022, years 2014-2023
     * t10476 Prodlists 2016/2019/2022 "série nova", 2024 onward
   For a year present in more than one table the newest table wins. The 2024
   "série nova" is a methodology break (beer produced jumps ~20% vs 2023), so
   every row carries the `Series` it came from. Publication lag: ~18-20 months
   after year end (2024 data released mid-2026).

The monthly cycle (PIM-PF 11.1 / 11.2) is already in BR_INDUSTRIAL_PRODUCTION;
this file carries the level only.
Receita Federal's SICOBE (the only official monthly litres series) was switched
off in 2016 and has not been reinstated; MAPA's Anuário da Cerveja and ABIR /
CervBrasil publish annual figures only in PDFs/press releases, with no API.

Usage:
    python extractors/br_beverage_volumes.py --csv-only   # fetch + save CSV only
    python extractors/br_beverage_volumes.py              # pipeline entry (CSV + offline_io hook)
"""
import io
import logging
import ssl
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests as rq
from requests.adapters import HTTPAdapter

from import_utils import save_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SIDRA = "https://apisidra.ibge.gov.br/values"

# PIA-Produto tables, newest first (priority when a year appears in several).
# table -> (classification id, {prodlist code: category id}, series label)
PIA_TABLES = {
    10476: (1264, {
        "1113.2020": 52545, "1122.2090": 52562, "1121.2010": 52549, "1121.2020": 52550,
        "1122.2010": 52553, "1122.2015": 52554, "1122.2020": 52555, "1122.2035": 52556,
        "1122.2040": 52557,
    }, "PIA-Produto serie nova (t10476, 2024+)"),
    7752: (1264, {
        "1113.2020": 52545, "1122.2090": 52562, "1121.2010": 52549, "1121.2020": 52550,
        "1122.2010": 52553, "1122.2015": 52554, "1122.2020": 52555, "1122.2035": 52556,
        "1122.2040": 52557,
    }, "PIA-Produto Prodlist 2016-2022 (t7752, 2014-2023)"),
    5806: (718, {
        "1113.2020": 34343, "1122.2090": 34360, "1121.2010": 34347, "1121.2020": 34348,
        "1122.2010": 34351, "1122.2015": 34352, "1122.2020": 34353, "1122.2035": 34354,
        "1122.2040": 34355,
    }, "PIA-Produto Prodlist 2013 (t5806, 2005-2013)"),
}

PRODUCTS = {
    "1113.2020": ("Beer", "Beer"),
    "1122.2090": ("Soft drinks", "NAB"),
    "1121.2010": ("Mineral water", "Water"),
    "1121.2020": ("Purified water with salts", "Water"),
    "1122.2010": ("Flavoured water", "NAB"),
    "1122.2015": ("Energy drinks", "NAB"),
    "1122.2020": ("Isotonic drinks", "NAB"),
    "1122.2035": ("Other non-alcoholic drinks", "NAB"),
    "1122.2040": ("Guarana natural RTD", "NAB"),
}

# SIDRA variables: quantity produced, quantity sold, value of production (R$ '000)
PIA_VARS = {"214": "produced_million_litres", "1982": "sold_million_litres",
            "215": "production_value_brl_million"}

# Unit -> multiplier to million litres (older Prodlist reports some items in litres)
TO_MILLION_LITRES = {"Mil litros": 1e-3, "Litros": 1e-6}

class TLSAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        context = ssl.create_default_context()
        context.check_hostname=True
        context.verify_mode = ssl.CERT_REQUIRED
        kwargs['ssl_context'] = context
        return super().init_poolmanager(*args, **kwargs)


def _num(s: pd.Series) -> pd.Series:
    """SIDRA uses '-' (zero/absent), 'X' (suppressed), '..'/'...' (n/a)."""
    return pd.to_numeric(s.replace({"-": np.nan, "X": np.nan, "..": np.nan, "...": np.nan}), errors="coerce")


class BrazilBeverageVolumesExtractor:
    """Brazil beer / soft-drink volumes: annual litres (PIA-Produto)."""

    def __init__(self):
        self.annual_filename = 'BR_BEVERAGES_VOLUME_ANNUAL.csv'
        self.session = rq.Session()
        self.session.mount('https://', TLSAdapter())

    def _get(self, path: str) -> pd.DataFrame:
        url = f"{SIDRA}/{path}"
        logger.info(f"GET {url}")
        r = self.session.get(url, timeout=(30, 180))
        r.raise_for_status()
        df = pd.read_json(io.StringIO(r.text), dtype=str)
        return df.iloc[1:].reset_index(drop=True)  # first row is the header legend

    def fetch_annual(self) -> pd.DataFrame:
        frames = []
        for table, (cls, cats, label) in PIA_TABLES.items():
            code_by_cat = {str(v): k for k, v in cats.items()}
            raw = self._get(f"t/{table}/n1/all/v/{','.join(PIA_VARS)}/p/all/c{cls}/"
                            f"{','.join(str(c) for c in cats.values())}")
            raw = raw.rename(columns={"D2C": "var", "D3C": "year", "D4C": "cat", "D4N": "ibge_name", "MN": "unit"})
            raw["code"] = raw["cat"].map(code_by_cat)
            raw["v"] = _num(raw["V"])
            vol = raw["var"].isin(["214", "1982"])
            mult = raw["unit"].map(TO_MILLION_LITRES)
            bad = vol & mult.isna()
            if bad.any():
                raise ValueError(f"t{table}: unexpected volume units {raw.loc[bad, 'unit'].unique()}")
            raw.loc[vol, "v"] = raw.loc[vol, "v"] * mult[vol]
            raw.loc[raw["var"] == "215", "v"] = raw.loc[raw["var"] == "215", "v"] / 1e3  # R$ '000 -> R$ mn
            # IBGE label as text ("1113.2020 Cervejas e chope ..."), so the code never parses as a number
            wide = raw.pivot_table(index=["year", "code", "ibge_name"], columns="var", values="v", aggfunc="first")
            wide = wide.rename(columns=PIA_VARS).reset_index()
            wide["Series"], wide["table"] = label, table
            frames.append(wide)

        df = pd.concat(frames, ignore_index=True)
        # newest table wins for a given year/product
        df["priority"] = df["table"].map({t: i for i, t in enumerate(PIA_TABLES)})
        df = df.sort_values("priority").drop_duplicates(["year", "code"], keep="first")
        df = df.dropna(subset=["produced_million_litres", "sold_million_litres"], how="all")

        df["date"] = pd.to_datetime(df["year"].astype(int).astype(str) + "-12-31")
        df["Product"] = df["code"].map(lambda c: PRODUCTS[c][0])
        df["Category"] = df["code"].map(lambda c: PRODUCTS[c][1])
        df["Prodlist"] = df["ibge_name"]
        df["produced_million_hl"] = (df["produced_million_litres"] / 100.0).round(5)
        df["sold_million_hl"] = (df["sold_million_litres"] / 100.0).round(5)
        cols = ["date", "Product", "Category", "Prodlist", "produced_million_litres", "sold_million_litres",
                "produced_million_hl", "sold_million_hl", "production_value_brl_million", "Series"]
        df = df[cols].sort_values(["Product", "date"]).reset_index(drop=True)
        logger.info(f"Annual: {len(df)} rows, {df['date'].min().year}-{df['date'].max().year}")
        return df

    def fetch_data(self):
        return self.fetch_annual()

    def save_to_csv(self, annual: pd.DataFrame):
        out = annual.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        path = save_dataset(out, self.annual_filename, index=False)
        logger.info(f"Saved {len(out)} rows to {path}")

    def extract(self):
        annual = self.fetch_data()
        self.save_to_csv(annual)
        return annual


def run():
    """Fetch, save CSVs and pass the series to the offline_io hook (pipeline entry point)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from offline_io import track_run, record_series  # noqa: E402

    with track_run("br_beverage_volumes") as stats:
        annual = BrazilBeverageVolumesExtractor().extract()
        jobs = [
            (annual, "produced_million_litres", "BR_BEVERAGES_VOLUME_ANNUAL",
             lambda r: {"product": r["Product"], "measure": "produced"}),
            (annual, "sold_million_litres", "BR_BEVERAGES_VOLUME_ANNUAL",
             lambda r: {"product": r["Product"], "measure": "sold"}),
        ]
        for df, col, sid, dims in jobs:
            db = df.assign(date=df["date"].dt.date, value=pd.to_numeric(df[col], errors="coerce"))
            db = db.dropna(subset=["value"])
            db["dims"] = db.apply(dims, axis=1)
            res = record_series(db[["date", "value", "dims"]], series_id=sid, run_id=stats["run_id"])
            stats["rows_written"] += res.rows_written
            stats["rows_added"] += res.rows_added
            stats["rows_revised"] += res.rows_revised
        return annual


if __name__ == "__main__":
    if "--csv-only" in sys.argv:
        BrazilBeverageVolumesExtractor().extract()
    else:
        run()
