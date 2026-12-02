# Fonte e obtenção dos dados

**Crédito:** Operador Nacional do Sistema Elétrico (ONS), Carga de Energia Diária, [ONS Dados Abertos](https://dados.ons.org.br/dataset/carga-energia). Licença Creative Commons Atribuição conforme o catálogo do ONS.

Arquivos congelados em 1º de dezembro de 2026:
- [2024](https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/CARGA_ENERGIA_2024.csv) — `e2efd55f73617e1e2f4195681e69677eb785b3b948becd1e92f4f98deb7585b0`
- [2025](https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/CARGA_ENERGIA_2025.csv) — `18d5f6ad9a8648c6758067fddd866ea5ab798a8e42b45679726b0d84a7ff91a6`
- [2026](https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/CARGA_ENERGIA_2026.csv) — `13184519ace005623983064b6bd2a0435b043ec3f97c048809bb56efbd2e7f33`

O software não altera os CSVs. Filtra `id_subsistema=SE` (Sudeste/Centro-Oeste), ordena os dias e constrói janelas; `resultados/` contém métricas e trilhas de busca derivadas. Consulte o [dicionário oficial](https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/DicionarioDados_Carga_Energia_Diaria.pdf). As linhas SE vão de 2024-01-01 a 2026-11-30 sem lacunas; o alvo do teste termina em 2026-10-31.


Os CSVs não são versionados neste repositório. Na pasta do capítulo, tente baixar as versões oficiais:

```bash
mkdir -p dados
for ano in 2024 2025 2026; do
  curl --fail --location --show-error --silent \
    "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/carga_energia_di/CARGA_ENERGIA_${ano}.csv" \
    --output "dados/CARGA_ENERGIA_${ano}.csv" || exit 1
done
shasum -a 256 dados/CARGA_ENERGIA_*.csv
```

Compare com os hashes acima. O ONS pode revisar os arquivos nos mesmos endereços, especialmente o do ano corrente. Caso algum hash não corresponda, substitua o arquivo pela cópia congelada do kit original do episódio, se tiver acesso. Sem a cópia correspondente, não é possível reproduzir exatamente o ensaio de referência. Não altere os hashes para fazer os testes passarem.
