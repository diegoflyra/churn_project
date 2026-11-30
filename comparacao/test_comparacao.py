import json
import os

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import comparacao as C  # noqa: E402
import comum  # noqa: E402


def _arquivo(tmp_path, nome, y, p_sementes, limiar, chave="teste", estragar=None):
    p = np.mean(p_sementes, 0)
    m = comum.metricas(y, p, limiar)
    m.update(ks_ic95=list(comum.bootstrap_ks(y, p, n=50)), ks_por_semente=[comum.ks(y, x) for x in p_sementes])
    if estragar:
        m[estragar] += 0.01
    arq = tmp_path / nome
    arq.write_text(json.dumps({chave: m, "p_sementes": [list(map(float, x)) for x in p_sementes],
                               "y_teste": [int(v) for v in y]}), encoding="utf-8")
    return str(arq)


def _dados(n=400, semente=0):
    rng = np.random.default_rng(semente)
    y = (rng.random(n) < 0.27).astype(int)
    p = [np.clip(0.3 + 0.3 * y + rng.normal(0, 0.2, n), 0.001, 0.999) for _ in range(3)]
    return y, p


def test_carregar_refaz_as_metricas_nos_dois_formatos(tmp_path):
    y, p = _dados()
    for chave in ("teste", "metricas"):
        d = C.carregar("m", "v", _arquivo(tmp_path, f"{chave}.json", y, p, 0.45, chave), raiz=str(tmp_path))
        assert np.allclose(d["p"], np.mean(p, 0))
        assert d["metricas"]["ks"] == pytest.approx(comum.ks(y, np.mean(p, 0)))
        assert d["p_sementes"].shape == (3, len(y))


@pytest.mark.parametrize("campo", ["precision", "recall", "ks"])
def test_carregar_recusa_metrica_que_nao_bate_com_as_previsoes(tmp_path, campo):
    y, p = _dados()
    with pytest.raises(ValueError, match=campo):
        C.carregar("m", "v", _arquivo(tmp_path, "x.json", y, p, 0.45, estragar=campo), raiz=str(tmp_path))


def test_carregar_todos_exige_o_mesmo_teste(tmp_path):
    y, p = _dados()
    y2 = y.copy()
    y2[0] = 1 - y2[0]
    fontes = {"a": ("v", _arquivo(tmp_path, "a.json", y, p, 0.45)), "b": ("v", _arquivo(tmp_path, "b.json", y2, p, 0.45))}
    with pytest.raises(ValueError, match="y_teste"):
        C.carregar_todos(fontes, raiz=str(tmp_path))


def test_precisao_no_recall_e_no_topo_em_exemplo_feito_a_mao():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 1])
    p = np.array([.9, .8, .7, .6, .5, .4, .3, .2])
    # recall >= 0,75 pede os 4 primeiros (3 de 4 churners): precisao 3/4
    assert C.precisao_no_recall(y, p, 0.75) == pytest.approx(3 / 4)
    # recall 1 so com os 8: precisao 4/8
    assert C.precisao_no_recall(y, p, 1.0) == pytest.approx(4 / 8)
    assert C.no_topo(y, p, 4) == {"precision": 3 / 4, "recall": 3 / 4}


def test_ic_classificacao_contem_o_valor_no_limiar():
    y, p = _dados(2000)
    p = np.mean(p, 0)
    m = comum.metricas(y, p, 0.45)
    ic = C.ic_classificacao(y, p, 0.45, n=300)
    for k in ("precision", "recall", "f1"):
        assert ic[k][0] < m[k] < ic[k][1]


def test_erros_em_comum_conta_por_cliente(tmp_path):
    y = np.array([1, 1, 0, 0])
    # a erra os clientes 0 e 2; b erra os clientes 0 e 3: so o cliente 0 (churn) e errado pelos dois
    da = dict(y=y, p=np.array([.1, .9, .9, .1]), metricas={"limiar": .5})
    db = dict(y=y, p=np.array([.1, .9, .1, .9]), metricas={"limiar": .5})
    e = C.erros_em_comum({"a": da, "b": db})
    assert (e["fn_todos"], e["fp_todos"], e["fn_algum"], e["fp_algum"], e["acertam_todos"]) == (1, 0, 1, 2, 1)


def test_para_graficos_serve_aos_graficos_do_grupo(tmp_path):
    import sys
    sys.path.insert(0, os.path.join(C.RAIZ, "graficos"))
    import graficos as G
    y, p = _dados()
    res = {}
    for m in ("xgboost", "tabpfn_v2"):
        d = C.carregar(m, "v", _arquivo(tmp_path, f"{m}.json", y, p, 0.45), raiz=str(tmp_path))
        res[C.CHAVE_GRAFICOS.get(m, m)] = C.para_graficos(d, {"max_depth": .7, "perda": .3} if m == "xgboost" else None)
    for f in (G.plot_roc_overlay, G.plot_pr_overlay, G.plot_ks_overlay, G.plot_barras_ks_com_ic, G.plot_matrizes_confusao,
              G.plot_correlacao_prob, G.plot_importancias_painel):
        f(res)
    mt = res["xgboost"]["metricas_teste_prob_media"]
    assert mt["tn"] + mt["fp"] + mt["fn"] + mt["tp"] == len(y)
    assert set(res) == {"xgboost", "tabpfn"}


def test_exportar_grava_o_formato_dos_graficos(tmp_path):
    import optuna
    y, p = _dados()
    os.makedirs(tmp_path / "resultados")
    arq = _arquivo(tmp_path, "teste.json", y, p, 0.45)
    with open(tmp_path / "resultados" / "placar.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(modelo="xgboost", rotulo="final", config={"hp": {"a": 1}}, ks_kfold=.55, oof="x.npy")) + "\n")
    st = optuna.create_study(study_name="xgboost", storage=f"sqlite:///{tmp_path / 'x.db'}", direction="maximize",
                             sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(lambda t: -(t.suggest_float("a", 0, 1) - .3) ** 2 + 0.01 * t.suggest_float("b", 0, 1), n_trials=12)
    destino = C.exportar("xgboost", raiz=str(tmp_path), fontes={"xgboost": ("final", arq)},
                         estudos={"xgboost": (str(tmp_path / "x.db"), "xgboost")})
    r = json.load(open(destino, encoding="utf-8"))
    assert r["rotulo"] == "final" and r["melhor_config"] == {"hp": {"a": 1}} and r["placar"]["ks_kfold"] == .55
    assert r["y_teste"] == [int(v) for v in y] and len(r["probabilidades_teste_media"]) == len(y)
    assert r["teste_resumo_5_sementes"]["ks"]["media"] == pytest.approx(comum.ks(y, np.mean(p, 0)))
    assert set(r["importancias_optuna"]) == {"a", "b"} and r["estudo"]["n_trials"] == 12
    assert r["importancias_optuna"]["a"] > r["importancias_optuna"]["b"]


@pytest.mark.skipif(not all(os.path.isfile(os.path.join(C.RAIZ, a)) for _, a in C.FONTES.values()),
                    reason="arquivos de teste dos modelos fora do repositorio")
def test_fontes_do_repositorio_batem_e_usam_o_mesmo_teste():
    dados = C.carregar_todos()
    assert set(dados) == set(C.FONTES)
    assert all(d["ks_placar"] is not None for d in dados.values())
    assert len(next(iter(dados.values()))["y"]) == 1761
