"""Comparacao final no teste: a versao adotada de cada modelo, lida do arquivo de teste dela.

O placar (resultados/placar.jsonl e as execucoes do minerado) ja escolheu a versao de cada modelo pela regra do grupo, o
maior KS do placar. Aqui nada e escolhido: so se mede, no teste, o que cada modelo adotou.

Todos os arquivos de teste tem o mesmo conteudo: as metricas no teste (`teste` ou `metricas`), a previsao de cada semente
(`p_sementes`) e o alvo (`y_teste`). O limiar de cada modelo veio da OOF do placar dele, nunca do teste; `carregar` refaz
as metricas a partir das previsoes e confere com as gravadas.

`exportar` grava resultados/<modelo>.json no formato que graficos/graficos.py le (docs/pre-proposta.md, "Integracao").
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)
import comum  # noqa: E402

_MIN = os.path.join("resultados", "minerado")
_ARVORES = os.path.join(_MIN, "minerado-arvores-mitra-20261130-0838")
_REDES = os.path.join(_MIN, "minerado-redes-20261130-1031")
_TABPFN = os.path.join(_MIN, "minerado-tabpfn-20261130-1521")

# modelo -> (versao adotada, arquivo com as previsoes dela no teste), relativo a RAIZ.
FONTES = {
    "mlp": ("m7_triagem", os.path.join("resultados", "mlp", "mlp-fase7-20261120-1522", "mlp_fase7_final.json")),
    "ft_transformer": ("f7_triagem", os.path.join("resultados", "ft_transformer", "ft-final-20261120-1529", "ft_final.json")),
    "xgboost": ("final", os.path.join("resultados", "xgboost", "teste.json")),
    "gradient_boosting": ("minerado", os.path.join(_ARVORES, "teste_gradient_boosting.json")),
    "mitra": ("minerado", os.path.join(_ARVORES, "teste_mitra.json")),
    "kan": ("minerado", os.path.join(_REDES, "teste_kan.json")),
    "stab": ("minerado", os.path.join(_REDES, "teste_stab.json")),
    "tabkan": ("minerado", os.path.join(_REDES, "teste_tabkan.json")),
    "tabpfn_v2": ("minerado", os.path.join(_TABPFN, "teste_tabpfn_v2.json")),
}

NOMES = {"mlp": "MLP", "ft_transformer": "FT-Transformer", "xgboost": "XGBoost", "gradient_boosting": "Gradient Boosting",
         "mitra": "Mitra", "kan": "KAN", "stab": "STab", "tabkan": "TabKAN", "tabpfn_v2": "TabPFN v2"}

# Estudos do Optuna dos modelos que exportam resultados/<modelo>.json aqui: (arquivo SQLite, nome do estudo).
ESTUDOS = {
    "xgboost": (os.path.join("resultados", "xgboost", "xgboost.db"), "xgboost"),
    "gradient_boosting": (os.path.join("resultados", "gradient_boosting", "gradient_boosting.db"), "gradient_boosting"),
    "mitra": (os.path.join("resultados", "mitra", "mitra.db"), "mitra"),
}

_CAMPOS_METRICAS = ("ks", "auroc", "precision", "recall", "f1", "mse", "ce")


def _caminho(arq, raiz=RAIZ):
    return arq if os.path.isabs(arq) else os.path.join(raiz, arq)


def carregar(modelo, rotulo, arquivo, raiz=RAIZ):
    """As previsoes de um arquivo de teste, com as metricas refeitas e conferidas contra as gravadas."""
    d = json.load(open(_caminho(arquivo, raiz), encoding="utf-8"))
    gravado = d.get("teste") or d.get("metricas")
    if gravado is None:
        raise KeyError(f"{arquivo}: sem 'teste' nem 'metricas'")
    y = np.asarray(d["y_teste"], dtype=int)
    p_sementes = np.asarray(d["p_sementes"], dtype=float).reshape(-1, len(y))
    p = p_sementes.mean(0)
    m = comum.metricas(y, p, gravado["limiar"])
    for k in _CAMPOS_METRICAS:
        if abs(m[k] - gravado[k]) > 1e-6:
            raise ValueError(f"{modelo}: {k} refeito ({m[k]:.6f}) difere do gravado ({gravado[k]:.6f}) em {arquivo}")
    if m["confusao"] != gravado["confusao"]:
        raise ValueError(f"{modelo}: matriz de confusao refeita difere da gravada em {arquivo}")
    return dict(modelo=modelo, rotulo=rotulo, arquivo=arquivo, y=y, p_sementes=p_sementes, p=p, metricas=m,
                ks_ic95=gravado.get("ks_ic95") or list(comum.bootstrap_ks(y, p)),
                ks_por_semente=gravado.get("ks_por_semente") or [comum.ks(y, x) for x in p_sementes])


def ks_placar(modelo, rotulo, raiz=RAIZ):
    """KS do placar da versao adotada: do placar do repositorio ou, se nao estiver la, do resumo de uma execucao do minerado."""
    for r in comum.ler_placar(os.path.join(raiz, "resultados")):
        if r["modelo"] == modelo and r["rotulo"] == rotulo:
            return r["ks_kfold"]
    for arq in sorted(glob.glob(os.path.join(raiz, _MIN, "*", "resumo.json"))):
        for r in json.load(open(arq, encoding="utf-8")):
            if r["modelo"] == modelo and r["adotado"] == rotulo:
                return r["ks_minerado"] if rotulo == "minerado" else r["ks_antes"]
    return None


def carregar_todos(fontes=None, raiz=RAIZ):
    """{modelo: dados} na ordem de `fontes`. Aborta se o teste nao for o mesmo em todos."""
    fontes = fontes or FONTES
    dados = {}
    for m, (rotulo, arq) in fontes.items():
        dados[m] = carregar(m, rotulo, arq, raiz)
        dados[m]["ks_placar"] = ks_placar(m, rotulo, raiz)
    ys = [d["y"] for d in dados.values()]
    if any(not np.array_equal(ys[0], y) for y in ys[1:]):
        raise ValueError("o y_teste nao e o mesmo em todos os modelos")
    return dados


# ---------------------------------------------------------------- precision e recall comparaveis
def precisao_no_recall(y, p, alvo):
    """Maior precisao entre os limiares que pegam pelo menos `alvo` dos que cancelam."""
    prec, rec, _ = precision_recall_curve(y, p)
    return float(prec[rec >= alvo].max())


def no_topo(y, p, n_alertas):
    """Precisao e recall alertando os `n_alertas` clientes de maior probabilidade."""
    y = np.asarray(y)
    topo = np.argsort(-np.asarray(p), kind="stable")[:n_alertas]
    vp = int(y[topo].sum())
    return dict(precision=vp / n_alertas, recall=vp / int(y.sum()))


def ic_classificacao(y, p, limiar, n=1000, semente=0):
    """IC95 por bootstrap de clientes para precision, recall e F1 no limiar do modelo."""
    y = np.asarray(y)
    pred = (np.asarray(p) >= limiar).astype(int)
    rng = np.random.default_rng(semente)
    out = {"precision": [], "recall": [], "f1": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vp = int(((pred[i] == 1) & (y[i] == 1)).sum())
        pp, pos = int(pred[i].sum()), int(y[i].sum())
        prec = vp / pp if pp else 0.0
        rec = vp / pos if pos else 0.0
        out["precision"].append(prec)
        out["recall"].append(rec)
        out["f1"].append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def tabela(dados):
    """Uma linha por modelo, do maior KS no teste para o menor."""
    import pandas as pd
    rows = []
    for m, d in dados.items():
        y, p, mt = d["y"], d["p"], d["metricas"]
        (vn, fp), (fn, vp) = mt["confusao"]
        ic = ic_classificacao(y, p, mt["limiar"])
        topo = no_topo(y, p, int(y.sum()))
        rows.append(dict(
            modelo=NOMES.get(m, m), versao=d["rotulo"], ks_placar=d["ks_placar"], ks_teste=mt["ks"],
            ks_ic95=f"{d['ks_ic95'][0]:.3f} a {d['ks_ic95'][1]:.3f}", auroc=mt["auroc"], ap=float(average_precision_score(y, p)),
            limiar=mt["limiar"], precision=mt["precision"], precision_ic95=f"{ic['precision'][0]:.3f} a {ic['precision'][1]:.3f}",
            recall=mt["recall"], recall_ic95=f"{ic['recall'][0]:.3f} a {ic['recall'][1]:.3f}", f1=mt["f1"],
            prec_recall80=precisao_no_recall(y, p, 0.80), prec_rec_topo=topo["precision"],
            vn=vn, fp=fp, fn=fn, vp=vp, mse=mt["mse"], ce=mt["ce"]))
    return pd.DataFrame(rows).sort_values("ks_teste", ascending=False).reset_index(drop=True)


def pareado(dados, referencia):
    """KS no teste de cada modelo contra a referencia, pareado nos mesmos clientes (bootstrap de comum.comparar_placar)."""
    y = dados[referencia]["y"]
    ref = dados[referencia]["p_sementes"]
    return {m: comum.comparar_placar(y, ref, d["p_sementes"]) for m, d in dados.items() if m != referencia}


def erros_em_comum(dados):
    """Cada modelo no proprio limiar: quantos clientes todos erram, e quantos pelo menos um erra."""
    y = next(iter(dados.values()))["y"]
    pred = np.vstack([(d["p"] >= d["metricas"]["limiar"]).astype(int) for d in dados.values()])
    erra = pred != y
    return dict(clientes=len(y), churn=int(y.sum()),
                fn_todos=int((erra.all(0) & (y == 1)).sum()), fp_todos=int((erra.all(0) & (y == 0)).sum()),
                fn_algum=int((erra.any(0) & (y == 1)).sum()), fp_algum=int((erra.any(0) & (y == 0)).sum()),
                acertam_todos=int((~erra).all(0).sum()))


def media_dos_modelos(dados):
    """A media simples das probabilidades dos modelos (pre-proposta): so KS e AUROC, porque nao ha OOF dela para o limiar."""
    from sklearn.metrics import roc_auc_score
    y = next(iter(dados.values()))["y"]
    # cada modelo pesa igual: a media das sementes de cada um, depois a media entre os modelos
    p = np.mean([d["p"] for d in dados.values()], 0)
    return dict(p=p, ks=comum.ks(y, p), ks_ic95=list(comum.bootstrap_ks(y, p)), auroc=float(roc_auc_score(y, p)))


# ---------------------------------------------------------------- formato de graficos/graficos.py
CHAVE_GRAFICOS = {"tabpfn_v2": "tabpfn"}


def para_graficos(d, importancias=None):
    """O conteudo que graficos/graficos.py le de resultados/<modelo>.json."""
    (vn, fp), (fn, vp) = d["metricas"]["confusao"]
    r = dict(y_teste=[int(v) for v in d["y"]], probabilidades_teste_media=[float(v) for v in d["p"]],
             teste_resumo_5_sementes=dict(ks=dict(media=d["metricas"]["ks"], ic95_bootstrap=list(d["ks_ic95"]),
                                                  por_semente=list(d["ks_por_semente"]))),
             metricas_teste_prob_media=dict(tn=vn, fp=fp, fn=fn, tp=vp, **{k: d["metricas"][k] for k in
                                                                            ("precision", "recall", "f1", "limiar")}))
    if importancias:
        r["importancias_optuna"] = dict(importancias)
    return r


def importancias(db, nome, raiz=RAIZ, sementes=10):
    """Importancias do Optuna: media do fANOVA em `sementes` sementes fixas. Com uma semente so, a importancia de um mesmo
    parametro variou ate 4 vezes entre sementes nestes estudos (subsample do Gradient Boosting: 0,045 a 0,206)."""
    import optuna
    st = optuna.load_study(study_name=nome, storage=f"sqlite:///{_caminho(db, raiz)}")
    rodadas = [optuna.importance.get_param_importances(st, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=s))
               for s in range(sementes)]
    imp = {k: float(np.mean([r.get(k, 0.0) for r in rodadas])) for k in rodadas[0]}
    imp = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    ok = [t for t in st.trials if t.state.name == "COMPLETE"]
    return imp, dict(
        n_trials=len(st.trials), n_completos=len(ok), ks_trial0=st.trials[0].value, melhor_ks=st.best_value,
        melhor_trial=st.best_trial.number, tempo_parede_s=st.user_attrs.get("tempo_parede_s"),
        importancias_fanova_sementes=sementes)


def exportar(modelo, raiz=RAIZ, fontes=None, estudos=None):
    """Grava resultados/<modelo>.json: versao adotada, linha do placar, estudo, metricas e previsoes no teste."""
    fontes, estudos = fontes or FONTES, estudos or ESTUDOS
    rotulo, arq = fontes[modelo]
    d = carregar(modelo, rotulo, arq, raiz)
    linha = next(r for r in comum.ler_placar(os.path.join(raiz, "resultados")) if r["modelo"] == modelo and r["rotulo"] == rotulo)
    imp, estudo = importancias(*estudos[modelo], raiz=raiz) if modelo in estudos else (None, None)
    fora = {"modelo", "rotulo", "config", "oof", "assinatura"}
    saida = dict(modelo=modelo, rotulo=rotulo, melhor_config=linha["config"],
                 placar={k: v for k, v in linha.items() if k not in fora}, estudo=estudo,
                 teste=dict(d["metricas"], ks_ic95=list(d["ks_ic95"]), ks_por_semente=list(d["ks_por_semente"])),
                 arquivo_teste=arq.replace(os.sep, "/"), p_sementes=d["p_sementes"].tolist(),
                 probabilidades_teste=[float(v) for v in d["p"]], **para_graficos(d, imp))
    destino = os.path.join(raiz, "resultados", f"{modelo}.json")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False)
    return destino


if __name__ == "__main__":
    for m in sys.argv[1:] or ["xgboost", "gradient_boosting", "mitra"]:
        print("gravado:", exportar(m))
