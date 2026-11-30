"""Dataset minerado em todos os modelos: a configuracao adotada de cada um, sem mudar nada, e a mesma com as 8 features.

As 8 features vieram da analise de erro das previsoes fora da dobra (3 no MLP, fase 4; 5 no FT-Transformer, fase 7) e sao
regras fixas sobre as colunas de cada cliente (comum.FEATURES): nao dependem do alvo, entao nao vazam. Hiperparametros,
oversampling, precisao e parada ficam como o modelo adotou.

Protocolo (o mesmo para todos): placar comum 3x5 (comum.medir_placar), veredito pareado contra a linha adotada, adocao
pela regra do grupo (maior KS do placar) e o teste medido uma vez, so na versao adotada que ainda nao tinha teste.

Cada modelo vira um `Spec`: a configuracao adotada, como medir uma configuracao no placar e como prever o teste.
"""
import importlib.util, json, os, sys
from dataclasses import dataclass
from typing import Callable

import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, RAIZ)
import comum  # noqa: E402

MINERADO = ("tenure_1", "cliente_novo", "delta_preco",                                     # MLP, fase 4
            "cobranca_razao", "antigo", "caro_sem_backup", "fibra_sem_protecao", "atrito_pagamento")  # FT, fase 7
ROTULO_MINERADO = "minerado"
f32 = lambda a: np.asarray(a, dtype="float32")


def carregar_modelo(nome):
    """experimentos/<nome>/modelo.py com um nome proprio (todos se chamam modelo.py)."""
    pasta = os.path.join(RAIZ, "experimentos", nome)
    if pasta not in sys.path:
        sys.path.insert(0, pasta)
    spec = importlib.util.spec_from_file_location(f"modelo_{nome}", os.path.join(pasta, "modelo.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def com_minerado(features):
    """As features adotadas mais as do dataset minerado, sem repetir, na ordem."""
    return tuple(dict.fromkeys(tuple(features or ()) + MINERADO))


def dados():
    X_tr, X_te, y_tr, y_te = comum.dividir(comum.carregar_df())
    return X_tr, X_te, y_tr, y_te


def _divisao_parada(y, s):
    return train_test_split(np.arange(len(y)), test_size=comum.PLACAR_FRACAO_PARADA, stratify=y, random_state=comum.SEMENTE + s)


@dataclass
class Spec:
    modelo: str
    rotulo_base: str                 # linha adotada no placar (ja existe em resultados/ ou e medida aqui)
    config_base: dict                # {"hp": ..., "features": [...], ...}
    medir: Callable                  # config -> medida de comum.medir_placar
    prever_teste: Callable           # (config, linha_do_placar, n_sementes) -> lista de previsoes no teste, uma por semente
    ja_no_placar: bool = False

    def config_minerado(self):
        return dict(self.config_base, features=list(com_minerado(self.config_base.get("features"))))


# ------------------------------------------------ XGBoost e Gradient Boosting (Rafael) ------------------------------------------------
def _arvores(nome, linha, threads):
    M = carregar_modelo(nome)
    cfg = {k: linha["config"][k] for k in ("hp", "features", "over")}

    def medir(c):
        X_tr, _, y_tr, _ = dados()
        return comum.medir_placar(X_tr, y_tr, M.ajustar_prever_de(c["hp"], tuple(c["features"]), c["over"]), threads=threads)

    def prever_teste(c, _linha, n):
        X_tr, X_te, y_tr, _ = dados()
        return M.final(c["hp"], X_tr, y_tr, X_te, n, tuple(c["features"]), c["over"])["p_sementes"]

    return Spec(nome, linha["rotulo"], cfg, medir, prever_teste, ja_no_placar=True)


# ------------------------------------------------ Mitra (Rafael) ------------------------------------------------
def _mitra(linha):
    M = carregar_modelo("mitra")
    cfg = {k: linha["config"][k] for k in ("hp", "features", "precisao")}

    def medir(c):
        X_tr, _, y_tr, _ = dados()
        return comum.medir_placar(X_tr, y_tr, M.ajustar_prever_de(c["hp"], tuple(c["features"]), c["precisao"]))

    def prever_teste(c, _linha, n):
        X_tr, X_te, y_tr, _ = dados()
        return M.final(c["hp"], X_tr, y_tr, X_te, n, tuple(c["features"]), c["precisao"])["p_sementes"]

    return Spec("mitra", linha["rotulo"], cfg, medir, prever_teste, ja_no_placar=True)


# ------------------------------------------------ KAN (Gabriel B) ------------------------------------------------
def _kan(pasta_resultados):
    K = carregar_modelo("kan")
    reg = json.load(open(os.path.join(pasta_resultados, "kan", "kan_fase4.json"), encoding="utf-8"))
    cfg = dict(hp=reg["config"], features=list(reg.get("features", [])), over=reg.get("over", True))
    hp = lambda c: dict(c["hp"], hidden=tuple(c["hp"]["hidden"]))

    def medir(c):
        return K.avaliar_placar(hp(c), tuple(c["features"]), c["over"])

    def prever_teste(c, linha, n):     # passos: a mediana das paradas no placar, como na fase 5 da KAN
        return [K.prever_teste(hp(c), tuple(c["features"]), c["over"], int(linha["steps_mediana"]), seed=500 + i) for i in range(n)]

    return Spec("kan", "adotado", cfg, medir, prever_teste)


# ------------------------------------------------ STab e TabKAN (Jefferson) ------------------------------------------------
def _jefferson(nome, pasta_resultados):
    """O melhor de 30 trials do estudo dele, no pre-processamento base do grupo (scaler e oversampling).
    No placar, a parada (early stopping) usa so os 20% internos, e a rede treina nos outros 80% da dobra."""
    M = carregar_modelo(nome)
    reg = json.load(open(os.path.join(pasta_resultados, f"{nome}.json"), encoding="utf-8"))
    cfg = dict(hp=reg["melhor_config"], features=[], over=True)

    def ajustar(c, X_ajuste, y_ajuste, X_parada, y_parada, X_aval, semente):
        Xa, ya, Xr = comum.preparar(X_ajuste, y_ajuste, pd.concat([X_parada, X_aval]), features=tuple(c["features"]), over=c["over"])
        Xp, Xv = f32(Xr.iloc[:len(X_parada)]), f32(Xr.iloc[len(X_parada):])
        if nome == "stab":             # a parada do STab e a perda nao supervisionada: so as colunas dos 20% internos
            (p,), _ = M.stab_fit_predict(f32(Xa), f32(ya), [Xv], c["hp"], semente, Xval_unsup=Xp)
        else:
            (p,), _ = M.tabkan_fit_predict(f32(Xa), f32(ya), [Xv], Xp, f32(y_parada), c["hp"], semente)
        return p

    def medir(c):
        X_tr, _, y_tr, _ = dados()

        def ajustar_prever(X, y, X_val, ajuste, parada, semente):
            return ajustar(c, X.iloc[ajuste], y.iloc[ajuste], X.iloc[parada], y.iloc[parada], X_val, semente)
        return comum.medir_placar(X_tr, y_tr, ajustar_prever)

    def prever_teste(c, _linha, n):
        X_tr, X_te, y_tr, _ = dados()
        y = np.asarray(y_tr)
        out = []
        for s in range(n):
            a1, a2 = _divisao_parada(y, s)
            out.append(ajustar(c, X_tr.iloc[a1], y_tr.iloc[a1], X_tr.iloc[a2], y_tr.iloc[a2], X_te, 42 + 1000 * s).tolist())
        return out

    return Spec(nome, "adotado", cfg, medir, prever_teste)


# ------------------------------------------------ TabPFN v2 (Gabriel A) ------------------------------------------------
# O campeao da fase 3 do notebook dele (A3_B4_AvgBefore_T0.95), copiado da celula que o define. Os dados dele: one-hot sem
# as variaveis agregadas do grupo (total_addons, PaymentMethod_Automatic), sem scaler, sem oversampling e com os 4 target
# encodings fora da dobra (os mesmos TE_GRUPOS do comum.py, m=20, 5 partes). Uma semente por divisao, como no placar dele.
TABPFN_ADOTADO = dict(
    model=dict(n_estimators=8, softmax_temperature=0.95, balance_probabilities=False, average_before_softmax=True,
               inference_config=dict(POLYNOMIAL_FEATURES=25, SUBSAMPLE_SAMPLES=3500, OUTLIER_REMOVAL_STD=4.0,
                                     FINGERPRINT_FEATURE=True, FEATURE_SHIFT_METHOD="shuffle")),
    te=["te_contrato_pag_net", "te_tenure_contrato", "te_net_protecao", "te_preco_contrato"], features=[])
SEM_AGREGADAS = ("total_addons", "PaymentMethod_Automatic")


def _tabpfn():
    import copy, gc

    def criar(model_cfg, semente):
        import torch
        from tabpfn import TabPFNClassifier
        cfg = dict(copy.deepcopy(model_cfg), random_state=int(semente), device="cuda" if torch.cuda.is_available() else "cpu")
        try:
            from tabpfn.constants import ModelVersion
            if hasattr(TabPFNClassifier, "create_default_for_version"):
                return TabPFNClassifier.create_default_for_version(ModelVersion.V2, **cfg)
        except ImportError:
            pass
        return TabPFNClassifier(**cfg)

    def ajustar(c, X_tr, y_tr, X_av, semente):
        X_tr, X_av = (X.drop(columns=[k for k in SEM_AGREGADAS if k in X.columns]) for X in (X_tr, X_av))
        if c["features"]:
            X_tr, X_av = comum.adicionar_features(X_tr, c["features"]), comum.adicionar_features(X_av, c["features"])
        if c["te"]:
            X_tr, X_av = comum.codificar_alvo(X_tr, y_tr, X_av, tuple(c["te"]))
        clf = criar(c["model"], semente)
        clf.fit(X_tr, np.asarray(y_tr))
        p = np.concatenate([clf.predict_proba(X_av.iloc[i:i + 256])[:, 1] for i in range(0, len(X_av), 256)]).astype(float)
        del clf
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        return p

    def medir(c):                      # sem parada: o TabPFN nao treina, o contexto e a dobra de treino inteira
        X_tr, _, y_tr, _ = dados()
        return comum.medir_placar(X_tr, y_tr, lambda X, y, X_val, ajuste, parada, semente: ajustar(c, X, y, X_val, semente))

    def prever_teste(c, _linha, n):
        X_tr, X_te, y_tr, _ = dados()
        return [ajustar(c, X_tr, y_tr, X_te, 42 + 1000 * s).tolist() for s in range(n)]

    return Spec("tabpfn_v2", "adotado", copy.deepcopy(TABPFN_ADOTADO), medir, prever_teste)


def modo_rapido():
    """So para validar o notebook: o placar com uma semente (5 divisoes). Use numa pasta vazia; os numeros nao valem."""
    import functools
    comum.divisoes_placar = functools.partial(comum.divisoes_placar, sementes=comum.PLACAR_SEMENTES[:1])


# ------------------------------------------------ montagem ------------------------------------------------
def specs(nomes, pasta_resultados=None, threads=1):
    """Os Specs pedidos, a partir do placar e dos registros versionados em resultados/."""
    pasta_resultados = pasta_resultados or os.path.join(RAIZ, "resultados")
    esc = json.load(open(os.path.join(pasta_resultados, "escolhidos.json"), encoding="utf-8"))
    linhas = {(r["modelo"], r["rotulo"]): r for r in comum.ler_placar(pasta_resultados)}
    adotada = lambda m: linhas[(m, esc[m]["rotulo"])]
    fab = {"xgboost": lambda: _arvores("xgboost", adotada("xgboost"), threads),
           "gradient_boosting": lambda: _arvores("gradient_boosting", adotada("gradient_boosting"), threads),
           "mitra": lambda: _mitra(adotada("mitra")),
           "kan": lambda: _kan(pasta_resultados),
           "stab": lambda: _jefferson("stab", pasta_resultados),
           "tabkan": lambda: _jefferson("tabkan", pasta_resultados),
           "tabpfn_v2": _tabpfn}
    return {n: fab[n]() for n in nomes}


def copiar_placar(origem, destino):
    """Todas as linhas e OOFs de resultados/ para a pasta da execucao (os vereditos pareados precisam das OOFs)."""
    import shutil
    if os.path.isfile(os.path.join(destino, "placar.jsonl")):
        return
    os.makedirs(os.path.join(destino, "placar_oof"), exist_ok=True)
    shutil.copy(os.path.join(origem, "placar.jsonl"), os.path.join(destino, "placar.jsonl"))
    shutil.copy(os.path.join(origem, "escolhidos.json"), os.path.join(destino, "escolhidos.json"))
    for r in comum.ler_placar(origem):
        shutil.copy(os.path.join(origem, r["oof"]), os.path.join(destino, r["oof"]))


def garantir(pasta, spec, rotulo, config, contra=None):
    """Mede e registra uma linha, ou devolve a que ja esta no placar com a mesma configuracao (retomar nao mede de novo)."""
    ja = {(r["modelo"], r["rotulo"]): r for r in comum.ler_placar(pasta)}.get((spec.modelo, rotulo))
    if ja is not None and json.dumps(ja["config"], sort_keys=True) == json.dumps(config, sort_keys=True):
        return ja
    X_tr, _, y_tr, _ = dados()
    medida = spec.medir(config)
    return comum.registrar_placar(pasta, spec.modelo, rotulo, config, medida, np.asarray(y_tr), comum.assinatura_treino(X_tr), contra)


def rodar(pasta, spec, n_sementes=5, revelar_teste=True, log=print):
    """As duas linhas, a adocao pela regra do grupo e o teste da adotada (uma vez). Devolve um resumo."""
    base = garantir(pasta, spec, spec.rotulo_base, spec.config_base)
    log(f"{spec.modelo}: {spec.rotulo_base} KS placar {base['ks_kfold']:.4f}")
    mine = garantir(pasta, spec, ROTULO_MINERADO, spec.config_minerado(), {"vs_adotado": (spec.modelo, spec.rotulo_base)})
    v = mine.get("vs_adotado") or {}
    log(f"{spec.modelo}: minerado KS placar {mine['ks_kfold']:.4f} | vs adotado: {v.get('veredito')} {v.get('delta', float('nan')):+.4f}")
    venc = mine if mine["ks_kfold"] > base["ks_kfold"] else base
    comum.adotar_placar(pasta, spec.modelo, venc["rotulo"],
                        f"Experimento do dataset minerado: maior KS do placar entre a configuracao adotada ({base['ks_kfold']:.4f}) "
                        f"e a mesma com as 8 features minerados ({mine['ks_kfold']:.4f}); veredito pareado: {v.get('veredito')} "
                        f"({v.get('delta', float('nan')):+.4f})")
    teste = None
    if revelar_teste and venc.get("ks_teste") is None:
        _, _, _, y_te = dados()
        p = [np.asarray(x, dtype=float).tolist() for x in spec.prever_teste(venc["config"], venc, n_sementes)]
        linha = comum.registrar_teste_placar(pasta, spec.modelo, venc["rotulo"], np.asarray(y_te), p)
        teste = metricas_teste(pasta, spec.modelo, venc["rotulo"], y_te, p)
        json.dump(dict(modelo=spec.modelo, rotulo=venc["rotulo"], config=venc["config"], teste=teste, p_sementes=p,
                       y_teste=[int(x) for x in y_te]), open(os.path.join(pasta, f"teste_{spec.modelo}.json"), "w"), default=float)
        log(f"{spec.modelo}: teste de {venc['rotulo']} KS {linha['ks_teste']:.4f}")
    return dict(modelo=spec.modelo, adotado_antes=spec.rotulo_base, ks_antes=base["ks_kfold"], ks_minerado=mine["ks_kfold"],
                veredito=v.get("veredito"), delta=v.get("delta"), adotado=venc["rotulo"],
                ks_teste=(teste or {}).get("ks", venc.get("ks_teste")))


def metricas_teste(pasta, modelo, rotulo, y_te, p_sementes):
    """Metricas do teste com o limiar do KS escolhido na OOF do placar (nunca no teste)."""
    X_tr, _, y_tr, _ = dados()
    linha = {(r["modelo"], r["rotulo"]): r for r in comum.ler_placar(pasta)}[(modelo, rotulo)]
    oof = np.load(os.path.join(pasta, linha["oof"])).reshape(-1, len(y_tr)).mean(0)
    y, p = np.asarray(y_te), np.mean(np.asarray(p_sementes, dtype=float), 0)
    m = comum.metricas(y, p, comum.limiar_ks(np.asarray(y_tr), oof))
    m["ks_ic95"] = [float(x) for x in comum.bootstrap_ks(y, p)]
    m["ks_por_semente"] = [comum.ks(y, np.asarray(x)) for x in p_sementes]
    return json.loads(json.dumps(m, default=float))
