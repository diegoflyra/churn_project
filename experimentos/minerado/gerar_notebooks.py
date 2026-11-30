"""Gera os notebooks do experimento do dataset minerado (um por grupo de modelos, para caber no limite do Kaggle).

Uso: python experimentos/minerado/gerar_notebooks.py
"""
import json, os

AQUI = os.path.dirname(os.path.abspath(__file__))

GRUPOS = {
    "minerado_arvores_mitra": dict(
        modelos=["xgboost", "gradient_boosting", "mitra"], mitra=True, tabpfn=False,
        titulo="XGBoost, Gradient Boosting e Mitra",
        custo="XGBoost ~6 min e Gradient Boosting ~2 min (CPU); Mitra ~7 min por linha na T4. Os três já têm a linha adotada no placar, então só a minerada é medida, mais o teste da versão adotada que ainda não o tiver (o Mitra nunca abriu o teste)."),
    "minerado_redes": dict(
        modelos=["kan", "stab", "tabkan"], mitra=False, tabpfn=False,
        titulo="KAN, STab e TabKAN",
        custo="Nenhum dos três tem linha no placar comum: cada um mede a configuração adotada e a minerada (15 divisões cada), e o teste da que for adotada. Estimativa: menos de 2 h na T4."),
    "minerado_tabpfn": dict(
        modelos=["tabpfn_v2"], mitra=False, tabpfn=True,
        titulo="TabPFN v2",
        custo="O TabPFN não treina: cada divisão é um ajuste de contexto (~20 s na T4). A configuração adotada (`A3_B4_AvgBefore_T0.95`, da fase 3 do notebook do Gabriel A) e a minerada vão ao placar, e o teste da que for adotada. Estimativa: menos de 30 min. Precisa do pacote `tabpfn`, instalado na primeira célula; o `HF_TOKEN` nos Secrets ajuda no download dos pesos."),
}


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(keepends=True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(keepends=True))


def notebook(nome, g):
    mods = ", ".join(f"`{m}`" for m in g["modelos"])
    cab = f"""
# Experimento: dataset minerado em {g['titulo']}

**O que muda.** Só os dados. Cada modelo ({mods}) usa a configuração que adotou (hiperparâmetros, oversampling, precisão, parada) e ganha as **8 features minerados** pela análise de erro das previsões fora da dobra:

| Feature | De onde veio | O que é |
|---|---|---|
| `tenure_1` | MLP, fase 4 | 1 mês de casa |
| `cliente_novo` | MLP, fase 4 | até 6 meses de casa |
| `delta_preco` | MLP, fase 4 | mensalidade − média histórica (TotalCharges / (tenure + 1)) |
| `cobranca_razao` | FT, fase 7 | TotalCharges / (MonthlyCharges × max(tenure, 1)) |
| `antigo` | FT, fase 7 | mais de 48 meses de casa |
| `caro_sem_backup` | FT, fase 7 | mensalidade > 98 e sem backup |
| `fibra_sem_protecao` | FT, fase 7 | fibra sem nenhum serviço de proteção |
| `atrito_pagamento` | FT, fase 7 | mês a mês, cheque eletrônico e fatura digital |

São regras fixas sobre as colunas de cada cliente: não usam o alvo, então não vazam. Com elas, o MLP e o FT tiveram os maiores KS do placar.

**Protocolo (o mesmo para todos os modelos).** Placar comum 3×5 (sementes 101 a 103, parada só nos 20% internos de cada dobra), veredito pareado contra a linha adotada (`vs_adotado`), adoção pela regra do grupo (**maior KS do placar**) e o **teste medido uma vez**, só na versão adotada que ainda não o tinha. O código está em `experimentos/minerado/minerado.py`.

**Custo.** {g['custo']}

## Como executar no Kaggle

1. *File → Import Notebook* → `experimentos/minerado/{nome}.ipynb`, com o dataset anexado.
2. *Add-ons → Secrets:* `GITHUB_TOKEN` (e `WANDB_API_KEY`, opcional). **Nunca escreva os tokens neste notebook.**
3. *Settings:* Internet **On** e acelerador **GPU T4 x1**.
4. Rode com `MODO_TESTE = True` (uma semente do placar, numa pasta descartável). Depois, com `False`, use *Save Version → Save & Run All (Commit)*. Se cair, rode de novo com o mesmo `RUN_NAME` e `RESUME_FROM = "github"`: as linhas já medidas não são medidas de novo.
"""
    cfg = f"""
# ===== Configuração da execução (edite aqui) =====
REPO_URL = "https://github.com/diegoflyra/churn_project.git"
BRANCH = "main"
RESULTS_REPO_URL = REPO_URL      # onde espelhar os resultados ("" = não enviar ao GitHub)
RESULTS_BRANCH = "resultados"    # branch órfã só de resultados
RUN_NAME = ""                    # vazio = "{nome.replace('_', '-')}-AAAAMMDD-HHMM"; fixe um nome para retomar
RESUME_FROM = ""                 # "" | "github" | pasta com os resultados de uma execução anterior
CSV_PATH = ""                    # vazio = procurar no repositório e em /kaggle/input
MODELOS = {g['modelos']!r}
N_SEMENTES = 5                   # sementes do teste da versão adotada
THREADS = 4                      # divisões em paralelo no XGBoost e no Gradient Boosting (não muda o resultado)
REVELAR_TESTE = True             # o teste só é medido na versão adotada, uma vez
USAR_GITHUB = True
MODO_TESTE = False               # True = uma semente do placar, numa pasta descartável; os números não servem
HORAS_LIMITE = 11.0              # não começa um modelo novo depois disso
"""
    clone = """
import importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path

INICIO = time.time()


def _secret(name):
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return ""


local = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "experimentos" / "minerado" / "minerado.py").exists()), None)
GITHUB_TOKEN = _secret("GITHUB_TOKEN")
if local:
    REPO_DIR = local
    print(f"Código: cópia local em {REPO_DIR}")
else:
    REPO_DIR = Path("/tmp/churn_project")
    url = REPO_URL.replace("https://", f"https://x-access-token:{GITHUB_TOKEN}@", 1) if GITHUB_TOKEN else REPO_URL
    shutil.rmtree(REPO_DIR, ignore_errors=True)
    if subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BRANCH, url, str(REPO_DIR)]).returncode != 0:
        raise RuntimeError(f"Falha ao clonar a branch {BRANCH}.")
    subprocess.run(["git", "-C", str(REPO_DIR), "remote", "set-url", "origin", REPO_URL])  # o token não fica salvo no clone
os.chdir(REPO_DIR)
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout.strip())
if not (REPO_DIR / "experimentos" / "minerado" / "minerado.py").is_file():
    raise RuntimeError(f"A branch {BRANCH} no GitHub ainda não tem experimentos/minerado/: faça o push do commit e rode de novo.")

# Instala só o que falta: o Kaggle já traz versões compatíveis com a GPU dele
IMPORTS = {"imbalanced-learn": "imblearn", "scikit-learn": "sklearn", "pykan==0.2.8": "kan"}
faltam = [p.strip() for p in open("requirements.txt", encoding="utf-8")
          if p.strip() and importlib.util.find_spec(IMPORTS.get(p.strip(), p.strip())) is None]
if faltam:
    print("Instalando:", ", ".join(faltam))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *faltam])
"""
    if g["mitra"]:
        clone += """
# O Mitra: o pip simula antes e para se fosse trocar o torch do Kaggle
sys.path.insert(0, str(REPO_DIR / "experimentos" / "mitra"))
import instalar
novos = instalar.instalar(permitir_trocar_torch=False)
print("Mitra:", "instalado agora" if novos else "já instalado")
"""
    if g["tabpfn"]:
        clone += """
# TabPFN v2: o pacote e os pesos (Hugging Face). O token so acelera o download e nunca fica no notebook
if importlib.util.find_spec("tabpfn") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn"])
if _secret("HF_TOKEN"):
    os.environ["HF_TOKEN"] = _secret("HF_TOKEN")
import tabpfn
print("tabpfn", getattr(tabpfn, "__version__", "?"))
"""
    pasta = f"""
sys.path[:0] = [str(REPO_DIR), str(REPO_DIR / "experimentos" / "minerado")]
import fluxo

WORKDIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else str(REPO_DIR)
RUN_NAME = RUN_NAME or time.strftime("{nome.replace('_', '-')}-%Y%m%d-%H%M")
if MODO_TESTE and not RUN_NAME.startswith("teste-"):
    RUN_NAME = "teste-" + RUN_NAME
PASTA = os.path.join(WORKDIR, "execucoes", RUN_NAME) if WORKDIR == str(REPO_DIR) else os.path.join(WORKDIR, "resultados_" + RUN_NAME)
os.makedirs(PASTA, exist_ok=True)
os.environ["CHURN_RESULTADOS"] = PASTA
os.environ["CHURN_CSV"] = fluxo.achar_csv(CSV_PATH)
if not USAR_GITHUB:
    RESULTS_REPO_URL = ""
if RESUME_FROM == "github":
    fluxo.baixar_github(PASTA, RUN_NAME, RESULTS_REPO_URL, GITHUB_TOKEN, RESULTS_BRANCH)
elif RESUME_FROM:
    shutil.copytree(RESUME_FROM, PASTA, dirs_exist_ok=True)


def salvar():
    return fluxo.salvar_github(PASTA, RUN_NAME, RESULTS_REPO_URL, GITHUB_TOKEN, RESULTS_BRANCH)


import numpy as np, pandas as pd, torch
import comum, minerado as MN

if MODO_TESTE:
    MN.modo_rapido()                     # pasta descartável e vazia: sem as linhas de resultados/
    shutil.copy(REPO_DIR / "resultados" / "escolhidos.json", PASTA)
    N_SEMENTES = 2
    print("MODO_TESTE: uma semente do placar. Os números não servem como resultado.")
else:
    MN.copiar_placar(str(REPO_DIR / "resultados"), PASTA)   # as linhas adotadas e as OOFs, para os vereditos pareados
pd.set_option("display.max_columns", None, "display.width", 220, "display.max_colwidth", 80)
print(f"RUN_NAME = {{RUN_NAME}} | resultados em {{PASTA}}")
print(f"CSV: {{os.environ['CHURN_CSV']}} | GPU: {{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'nenhuma'}}")
json.dump(dict(run=RUN_NAME, inicio=time.strftime("%Y-%m-%d %H:%M"), modelos=MODELOS), open(os.path.join(PASTA, "inicio.json"), "w"))
GITHUB_OK = bool(RESULTS_REPO_URL and GITHUB_TOKEN) and salvar()
print("GitHub:", "envio testado e funcionando" if GITHUB_OK else "desligado ou falhou (baixe a pasta de resultados no fim)")
"""
    rodar = """
SPECS = MN.specs(MODELOS, pasta_resultados=str(REPO_DIR / "resultados"), threads=THREADS)
for nome, sp in SPECS.items():
    print(f"{nome}: adotado = {sp.rotulo_base} | features adotadas {sp.config_base.get('features')} -> minerado {sp.config_minerado()['features']}")

RESUMO = []
for nome, sp in SPECS.items():
    if HORAS_LIMITE * 3600 - (time.time() - INICIO) <= 0:
        print(f"Limite de horas: {nome} fica para a próxima execução (RESUME_FROM = 'github').")
        break
    t0 = time.time()
    r = MN.rodar(PASTA, sp, n_sementes=N_SEMENTES, revelar_teste=REVELAR_TESTE)
    r["min"] = (time.time() - t0) / 60
    RESUMO.append(r)
    json.dump(RESUMO, open(os.path.join(PASTA, "resumo.json"), "w"), indent=1, default=float)
    salvar()                             # um modelo terminado já está no GitHub
"""
    fim = """
display(pd.DataFrame(RESUMO).round(4))
open(os.path.join(PASTA, "PLACAR.md"), "w", encoding="utf-8").write(comum.relatorio_placar(PASTA))
salvar()
print(f"Tempo total: {(time.time() - INICIO) / 3600:.2f} h")
print("Resultados em", PASTA)
"""
    cells = [md(cab), md("# 0. Preparação do ambiente"), code(cfg), code(clone), code(pasta),
             md("# 1. Adotado × minerado no placar, adoção e teste\n\n`vs_adotado` é o veredito pareado da linha minerada contra a adotada. A adoção segue a regra do grupo (maior KS do placar); o teste é medido uma vez, só na versão adotada."),
             code(rodar), md("# 2. Resumo"), code(fim),
             md("### 📝 Análise\n\n- **O dataset minerado subiu o KS de quais modelos?** _…_\n- **Algum veredito pareado foi de ganho?** _…_\n- **Quais versões foram adotadas e quanto deram no teste?** _…_")]
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                           language_info=dict(name="python")), nbformat=4, nbformat_minor=5)


if __name__ == "__main__":
    for nome, g in GRUPOS.items():
        arq = os.path.join(AQUI, f"{nome}.ipynb")
        json.dump(notebook(nome, g), open(arq, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print("gerado:", arq)
