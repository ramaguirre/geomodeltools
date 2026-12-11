"""Leapfrog planned-drillhole writer: column order, dip sign, defaults, rows left out, the Comment dict, the file's bytes."""
import ast

import pandas as pd
import pytest

from geomodeltools.planned import HEADER, main, planned_table, resolve_mapping, write_leapfrog_planned
from geomodeltools.tables import read_table

LEAPFROG_COLS = list(HEADER.values()) + ["Comment"]


def _plan():
    return pd.DataFrame({
        "Pozo": ["H1", "H2", "H3", "H4", "H2", None],
        "Este": [1000.5, 1000.5, 2000.0, 3000.0, 4000.0, 5000.0],
        "Norte": [7000.0, 7000.2, 8000.0, 9000.0, 9500.0, 9900.0],
        "Cota": [1600.0, 1607.0, 1500.0, 1400.0, 1300.0, 1200.0],
        "Az": [312.9, 90.0, None, 10.0, 20.0, 30.0],
        "Incl": [70.0, -65.5, 60.0, 80.0, 60.0, 60.0],
        "Largo": [900, 1000, 500, 400, 300, 200],
        "Lift": [0.5, None, 0, 0, 0, 0],
        "Estado": ["Construida", "Libre", "x", "Protección", "y", "z"],
        "Vacía": [None] * 6,
    })


MAP = {"hole": "Pozo", "x": "Este", "y": "Norte", "z": "Cota", "Azimuth": "Az", "DIP": "Incl", "Target Depth": "Largo", "lift": "Lift"}


def test_rows_dips_defaults_and_comment():
    table, rep = planned_table(_plan(), MAP)
    assert list(table.columns) == LEAPFROG_COLS
    assert list(table["Drillhole Name"]) == ["H1", "H2", "H4"]
    assert dict(rep.dropped) == {"H3": "no Azimuth", "H2": "the name is repeated (the first row with it is kept)",
                                 "row 7": "no drillhole name"}
    h1, h2 = table.iloc[0], table.iloc[1]
    assert (h1["Easting"], h1["Dip"], h1["Lift Rate"], h1["Distance"], h1["Target Depth"]) == ("1000.5", "70", "0.5", "10", "900")
    assert h2["Dip"] == "65.5" and rep.dips_flipped == ["H2"]
    assert rep.defaults_filled["lift"] == ["H2"] and rep.defaults_filled["distance"] == ["H1", "H2", "H4"]
    assert ast.literal_eval(table.iloc[2]["Comment"]) == {"Estado": "Proteccion"}   # accents removed, empty column left out
    assert any("both signs" in n for n in rep.notes)
    assert any("H1 and H2 share a collar" in n for n in rep.notes)


def test_exclude_and_no_comment():
    table, rep = planned_table(_plan(), MAP, exclude=["Estado"])
    assert set(table["Comment"]) == {""} and rep.comment_columns == []
    table, _ = planned_table(_plan(), MAP, comment=False)
    assert "Comment" not in table.columns


def test_leapfrog_names_need_no_mapping_and_errors_are_clear():
    df = pd.DataFrame({h: [1.0] for h in HEADER.values()} | {"Drillhole Name": ["A"]})
    assert resolve_mapping(df) == {f: h for f, h in HEADER.items()}
    with pytest.raises(ValueError, match="unknown field"):
        resolve_mapping(df, {"bogus": "Dip"})
    with pytest.raises(ValueError, match="no column 'nope'"):
        resolve_mapping(df, {"dip": "nope"})
    with pytest.raises(ValueError, match="no column given for Target Depth"):
        resolve_mapping(df.drop(columns="Target Depth"))


def test_spanish_csv_round_trip(tmp_path):
    """A semicolon, latin-1 file with a repeated and an unnamed column, written and read back."""
    src = tmp_path / "plan.csv"
    src.write_bytes("Pozo;X;Y;Z;Az;Dip;Largo;Estatus;Estatus;\r\nA1;1;2;3;45;-60;100;Libre;construida;nota ñ\r\n".encode("latin-1"))
    df, _ = read_table(src)
    out = tmp_path / "out.csv"
    rep = write_leapfrog_planned(df, {"hole": "Pozo", "x": "X", "y": "Y", "z": "Z", "azimuth": "Az", "dip": "Dip", "target": "Largo"}, out)
    raw = out.read_bytes()
    assert raw.isascii() and raw.count(b"\r\n") == 2
    back = pd.read_csv(out)
    assert list(back.columns) == LEAPFROG_COLS and rep.written == 1
    assert back.loc[0, "Dip"] == 60
    assert ast.literal_eval(back.loc[0, "Comment"]) == {"Estatus": "Libre", "Estatus_2": "construida", "col10": "nota n"}


def test_cli(tmp_path, capsys):
    src = tmp_path / "p.csv"
    _plan().to_csv(src, index=False)
    main([str(src), "--inspect"])
    assert "suggested mapping" in capsys.readouterr().out
    out = tmp_path / "o.csv"
    main([str(src), "--map", *(f"{k}={v}" for k, v in MAP.items()), "-o", str(out)])
    assert "3 holes written" in capsys.readouterr().out and len(pd.read_csv(out)) == 3
