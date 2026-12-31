src = open('tools/omniworld/bucket1_live_oracles.py').read()
old1 = "DEFAULT_TKG_200K_DB = Path('/var/lib/axon-forge/cere_cyber_tkg_200k.sqlite')"
new1 = old1 + "\nLOCAL_TKG_200K_CACHE = Path('/var/lib/axon-forge/cache/cere_tkg_v2_200k_balanced.sqlite')"
src = src.replace(old1, new1, 1)
old2 = """            fts = ' OR '.join(f'\"{t}\"' for t in fts_terms)
            try:
                rows = cur.execute(
                    f"SELECT {', '.join(cols)} FROM tkg_knowledge "
                    f"WHERE tkg_knowledge MATCH '{fts}' LIMIT 10",
                ).fetchall()
            except sqlite3.OperationalError:
                rows = cur.execute(
                    f"SELECT {', '.join(cols)} FROM tkg_knowledge LIMIT 200"
                ).fetchall()"""
new2 = """            fts = ' AND '.join(f'\"{t}\"' for t in fts_terms[:2]) if len(fts_terms) >= 2 else fts
            rows: list = []
            try:
                rows = cur.execute(
                    f"SELECT {', '.join(cols)} FROM tkg_knowledge "
                    f"WHERE tkg_knowledge MATCH '{fts}' LIMIT 10",
                ).fetchall()
            except sqlite3.OperationalError:
                pass
            if not rows:
                fts = ' OR '.join(f'\"{t}\"' for t in fts_terms[:2]) if len(fts_terms) >= 2 else fts
                try:
                    rows = cur.execute(
                        f"SELECT {', '.join(cols)} FROM tkg_knowledge "
                        f"WHERE tkg_knowledge MATCH '{fts}' LIMIT 10",
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = cur.execute(
                        f"SELECT {', '.join(cols)} FROM tkg_knowledge LIMIT 200"
                    ).fetchall()"""
assert old2 in src
src = src.replace(old2, new2, 1)
old3 = "    db_path = DEFAULT_TKG_200K_DB if db_path is None else Path(db_path)"
new3 = ("    db_path = (\n"
        "        (LOCAL_TKG_200K_CACHE if LOCAL_TKG_200K_CACHE.is_file() else DEFAULT_TKG_200K_DB)\n"
        "        if db_path is None else Path(db_path)")
assert old3 in src
src = src.replace(old3, new3, 1)
open('tools/omniworld/bucket1_live_oracles.py','w').write(src)
print('done')