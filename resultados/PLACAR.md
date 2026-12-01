# Placar

Gerado por `comum.relatorio_placar`. Regra em `docs/pre-proposta.md` ("Placar comum"): k-fold estratificado 3 x 5 (sementes 101, 102, 103), parada em 20% internos, veredito pareado pelo IC95 do bootstrap de clientes. O KS do placar decide; o teste so confere.

## Modelo adotado de cada um

| Modelo | Versao | KS placar | ep | KS teste | IC95 teste | AUROC teste | vs trial 0 | vs XGBoost | Motivo |
|---|---|---|---|---|---|---|---|---|---|
| ft_transformer | f7_triagem | 0.5573 | 0.0052 | 0.5487 | 0.508 a 0.591 | 0.8493 | ganhou (+0.0133) | empatou (+0.0033) | Maior KS do placar entre as versoes do FT nas fases 1-7 (0.5573); fase 7: o5_top3 com as cinco features da analise de erro (p_cinco). Contra o5_top3 e o5_top1_3redes empata. Exportado para o Hugging Face (5 sementes) |
| gradient_boosting | minerado | 0.5481 | 0.0066 | 0.5382 | 0.498 a 0.580 | 0.8439 | - | empatou (+0.0052) | Experimento do dataset minerado: maior KS do placar entre a configuracao adotada (0.5457) e a mesma com as 8 features minerados (0.5481); veredito pareado: empatou (+0.0054) |
| kan | minerado | 0.5577 | 0.0055 | 0.5523 | 0.513 a 0.594 | 0.8455 | - | ganhou (+0.0139) | Experimento do dataset minerado: maior KS do placar entre a configuracao adotada (0.5547) e a mesma com as 8 features minerados (0.5577); veredito pareado: empatou (+0.0054) |
| mitra | minerado | 0.5519 | 0.0063 | 0.5546 | 0.518 a 0.596 | 0.8523 | - | empatou (+0.0033) | Experimento do dataset minerado: maior KS do placar entre a configuracao adotada (0.5519) e a mesma com as 8 features minerados (0.5519); veredito pareado: empatou (+0.0035) |
| mlp | m7_triagem | 0.5536 | 0.0051 | 0.5414 | 0.505 a 0.585 | 0.8485 | ganhou (+0.0171) | empatou (+0.0050) | Maior KS do placar entre as 61 versoes das fases 1-7 (0.5536); fase 7: o MLP adotado na fase 6 (s6_rmsprop_ks_p50) com as cinco features da analise de erro do FT (p_cinco). Contra s6_rmsprop_ks_p50 empata (-0.0007 no veredito pareado); ganha do trial 0 (+0.0171) |
| stab | minerado | 0.5338 | 0.0071 | 0.5346 | 0.498 a 0.579 | 0.8469 | - | empatou (-0.0074) | Experimento do dataset minerado: maior KS do placar entre a configuracao adotada (0.5280) e a mesma com as 8 features minerados (0.5338); veredito pareado: empatou (+0.0097) |
| tabkan | minerado | 0.5453 | 0.0058 | 0.5542 | 0.509 a 0.594 | 0.8519 | - | empatou (-0.0028) | Experimento do dataset minerado: maior KS do placar entre a configuracao adotada (0.5357) e a mesma com as 8 features minerados (0.5453); veredito pareado: empatou (+0.0059) |
| tabpfn_v2 | minerado | 0.5553 | 0.0068 | 0.5476 | 0.510 a 0.589 | 0.8489 | - | empatou (+0.0047) | Experimento do dataset minerado: maior KS do placar entre a configuracao adotada (0.5510) e a mesma com as 8 features minerados (0.5553); veredito pareado: empatou (+0.0010) |
| xgboost | final | 0.5471 | 0.0067 | 0.5426 | 0.502 a 0.584 | 0.8462 | ganhou (+0.0200) | - | Experimento do dataset minerado: maior KS do placar entre a configuracao adotada (0.5471) e a mesma com as 8 features minerados (0.5469); veredito pareado: empatou (+0.0008) |

## ft_transformer: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_base | vs_melhor | KS teste |
|---|---|---|---|---|---|---|---|---|---|---|
| f7_triagem **(adotado)** | 0.5573 | 0.0052 | 0.5424 | 0.8480 | 0.1325 | 0.1337 | ganhou (+0.0133) | empatou (-0.0085) | empatou (-0.0023) | 0.5487 |
| o5_top1_3redes | 0.5568 | 0.0055 | 0.5447 | 0.8482 | 0.1319 | 0.1336 | ganhou (+0.0156) | empatou (+0.0001) | - | - |
| o5_top3 | 0.5562 | 0.0055 | 0.5508 | 0.8478 | 0.1323 | 0.1337 | ganhou (+0.0218) | empatou (+0.0063) | - | - |
| o7_top3 | 0.5557 | 0.0060 | 0.5468 | 0.8479 | 0.1328 | 0.1343 | ganhou (+0.0177) | empatou (-0.0041) | empatou (+0.0021) | - |
| o5_top2 | 0.5553 | 0.0059 | 0.5480 | 0.8475 | 0.1325 | 0.1340 | ganhou (+0.0189) | empatou (+0.0035) | - | - |
| o5_top1 | 0.5548 | 0.0055 | 0.5449 | 0.8480 | 0.1323 | 0.1338 | ganhou (+0.0159) | empatou (+0.0004) | - | - |
| o7_top2 | 0.5547 | 0.0061 | 0.5475 | 0.8476 | 0.1328 | 0.1342 | ganhou (+0.0185) | empatou (-0.0033) | empatou (+0.0028) | - |
| o7_top1 | 0.5547 | 0.0062 | 0.5487 | 0.8478 | 0.1330 | 0.1341 | ganhou (+0.0196) | empatou (-0.0022) | empatou (+0.0040) | - |
| o7_top1_3redes | 0.5546 | 0.0056 | 0.5445 | 0.8475 | 0.1327 | 0.1342 | ganhou (+0.0154) | empatou (-0.0064) | empatou (-0.0002) | - |
| f_trial0_tres | 0.5506 | 0.0065 | 0.5445 | 0.8476 | 0.1548 | 0.1606 | ganhou (+0.0155) | ganhou (+0.0155) | - | - |
| f_r_combo_moderado_tres_sem_over | 0.5503 | 0.0061 | 0.5421 | 0.8476 | 0.1309 | 0.1344 | empatou (+0.0130) | empatou (+0.0097) | - | - |
| t5_3redes | 0.5497 | 0.0056 | 0.5447 | 0.8478 | 0.1526 | 0.1609 | ganhou (+0.0157) | empatou (+0.0002) | - | - |
| t5_cos | 0.5483 | 0.0065 | 0.5409 | 0.8458 | 0.1542 | 0.1594 | empatou (+0.0118) | empatou (-0.0037) | - | - |
| t5_sem_over | 0.5478 | 0.0058 | 0.5364 | 0.8477 | 0.1315 | 0.1340 | empatou (+0.0073) | empatou (-0.0081) | - | - |
| t5_cab4 | 0.5475 | 0.0064 | 0.5366 | 0.8472 | 0.1537 | 0.1637 | empatou (+0.0076) | empatou (-0.0079) | - | - |
| t5_tok_cat | 0.5475 | 0.0057 | 0.5360 | 0.8459 | 0.1527 | 0.1617 | empatou (+0.0070) | empatou (-0.0085) | - | - |
| f_r_combo_moderado_tres | 0.5472 | 0.0069 | 0.5412 | 0.8470 | 0.1543 | 0.1645 | ganhou (+0.0122) | empatou (+0.0089) | - | - |
| f_r_drop_medio_tres | 0.5470 | 0.0068 | 0.5364 | 0.8467 | 0.1546 | 0.1647 | empatou (+0.0073) | empatou (+0.0057) | - | - |
| t5_cos_lr3e-4 | 0.5466 | 0.0072 | 0.5364 | 0.8464 | 0.1544 | 0.1685 | empatou (+0.0073) | empatou (-0.0082) | - | - |
| f_r_combo_moderado_tenure_1 | 0.5463 | 0.0060 | 0.5346 | 0.8476 | 0.1564 | 0.1735 | empatou (+0.0055) | empatou (+0.0022) | - | - |
| f_r_combo_moderado_delta_preco | 0.5460 | 0.0058 | 0.5354 | 0.8459 | 0.1556 | 0.1745 | empatou (+0.0063) | empatou (+0.0031) | - | - |
| t5_lr3e-4 | 0.5455 | 0.0074 | 0.5378 | 0.8460 | 0.1576 | 0.1585 | empatou (+0.0087) | empatou (-0.0068) | - | - |
| t5_mais_mtm_fibra | 0.5454 | 0.0061 | 0.5377 | 0.8466 | 0.1542 | 0.1612 | empatou (+0.0086) | empatou (-0.0069) | - | - |
| t5_lr1e-3 | 0.5453 | 0.0068 | 0.5407 | 0.8452 | 0.1582 | 0.1532 | empatou (+0.0116) | empatou (-0.0038) | - | - |
| t5_mais_n_protecao | 0.5452 | 0.0066 | 0.5371 | 0.8466 | 0.1537 | 0.1612 | empatou (+0.0080) | empatou (-0.0075) | - | - |
| t5_plr_s0.1 | 0.5448 | 0.0060 | 0.5358 | 0.8464 | 0.1546 | 0.1563 | empatou (+0.0068) | empatou (-0.0087) | - | - |
| r_combo_moderado | 0.5444 | 0.0059 | 0.5323 | 0.8448 | 0.1584 | 0.1715 | empatou (+0.0033) | - | - | - |
| t5_mais_tenure_ate_3 | 0.5444 | 0.0060 | 0.5348 | 0.8467 | 0.1542 | 0.1616 | empatou (+0.0057) | empatou (-0.0098) | - | - |
| t5_mais_atrito_pagamento | 0.5441 | 0.0066 | 0.5379 | 0.8466 | 0.1541 | 0.1609 | empatou (+0.0089) | empatou (-0.0066) | - | - |
| trial0_sem_over | 0.5440 | 0.0066 | 0.5314 | 0.8461 | 0.1322 | 0.1348 | empatou (+0.0024) | - | - | - |
| t5_cab2 | 0.5438 | 0.0064 | 0.5390 | 0.8448 | 0.1547 | 0.1590 | empatou (+0.0099) | empatou (-0.0055) | - | - |
| r_drop_medio | 0.5437 | 0.0063 | 0.5306 | 0.8444 | 0.1583 | 0.1717 | empatou (+0.0016) | - | - | - |
| t5_mais_fibra_sem_protecao | 0.5437 | 0.0061 | 0.5352 | 0.8469 | 0.1541 | 0.1618 | empatou (+0.0061) | empatou (-0.0094) | - | - |
| t5_mais_sozinho | 0.5437 | 0.0059 | 0.5392 | 0.8466 | 0.1539 | 0.1621 | empatou (+0.0101) | empatou (-0.0053) | - | - |
| t5_mais_novo_mes_a_mes | 0.5430 | 0.0060 | 0.5358 | 0.8469 | 0.1536 | 0.1627 | empatou (+0.0067) | empatou (-0.0087) | - | - |
| s_trial0_ks_p16 | 0.5429 | 0.0063 | 0.5324 | 0.8442 | 0.1575 | 0.1674 | empatou (+0.0033) | empatou (+0.0033) | - | - |
| s_trial0_ks_p32 | 0.5429 | 0.0063 | 0.5324 | 0.8442 | 0.1575 | 0.1674 | empatou (+0.0033) | empatou (+0.0033) | - | - |
| s_trial0_ks_p64 | 0.5429 | 0.0063 | 0.5324 | 0.8442 | 0.1575 | 0.1674 | empatou (+0.0033) | empatou (+0.0033) | - | - |
| t5_mais_tenure_ate_12 | 0.5425 | 0.0058 | 0.5344 | 0.8466 | 0.1541 | 0.1619 | empatou (+0.0053) | empatou (-0.0102) | - | - |
| f_r_combo_moderado_cliente_novo | 0.5424 | 0.0071 | 0.5324 | 0.8457 | 0.1579 | 0.1762 | empatou (+0.0033) | empatou (+0.0001) | - | - |
| s_r_drop_medio_perda_p32 | 0.5422 | 0.0063 | 0.5327 | 0.8443 | 0.1568 | 0.1684 | empatou (+0.0037) | empatou (+0.0021) | - | - |
| s_r_drop_medio_perda_p64 | 0.5422 | 0.0063 | 0.5327 | 0.8443 | 0.1568 | 0.1684 | empatou (+0.0037) | empatou (+0.0021) | - | - |
| t5_mais_log_tenure | 0.5420 | 0.0064 | 0.5387 | 0.8468 | 0.1533 | 0.1610 | empatou (+0.0096) | empatou (-0.0059) | - | - |
| r_combo_pesado | 0.5419 | 0.0061 | 0.5337 | 0.8450 | 0.1580 | 0.1666 | empatou (+0.0046) | - | - | - |
| r_drop_pesado | 0.5417 | 0.0061 | 0.5333 | 0.8454 | 0.1586 | 0.1707 | empatou (+0.0043) | - | - | - |
| g_b3_d128 | 0.5416 | 0.0070 | 0.5372 | 0.8458 | 0.1546 | 0.1635 | empatou (+0.0082) | - | - | - |
| t5_plr_s1 | 0.5416 | 0.0071 | 0.5358 | 0.8455 | 0.1472 | 0.1686 | empatou (+0.0068) | empatou (-0.0087) | - | - |
| g_b2_d64 | 0.5412 | 0.0066 | 0.5324 | 0.8452 | 0.1558 | 0.1684 | empatou (+0.0034) | - | - | - |
| g_b1_d192 | 0.5412 | 0.0067 | 0.5249 | 0.8428 | 0.1594 | 0.1651 | empatou (-0.0042) | - | - | - |
| g_b2_d128 | 0.5410 | 0.0061 | 0.5317 | 0.8458 | 0.1554 | 0.1662 | empatou (+0.0026) | - | - | - |
| r_l1_1e-5 | 0.5390 | 0.0065 | 0.5308 | 0.8449 | 0.1565 | 0.1649 | empatou (+0.0017) | - | - | - |
| g_b1_d128 | 0.5388 | 0.0071 | 0.5266 | 0.8420 | 0.1600 | 0.1658 | empatou (-0.0024) | - | - | - |
| s_r_drop_medio_ks_p16 | 0.5386 | 0.0069 | 0.5302 | 0.8451 | 0.1593 | 0.1715 | empatou (+0.0011) | empatou (-0.0005) | - | - |
| r_wd_1 | 0.5386 | 0.0066 | 0.5264 | 0.8451 | 0.1533 | 0.1633 | empatou (-0.0027) | - | - | - |
| r_l2_1e-3 | 0.5385 | 0.0070 | 0.5269 | 0.8446 | 0.1544 | 0.1659 | empatou (-0.0022) | - | - | - |
| t5_ffn2 | 0.5382 | 0.0073 | 0.5315 | 0.8455 | 0.1505 | 0.1621 | empatou (+0.0024) | perdeu (-0.0131) | - | - |
| r_l2_1e-4 | 0.5378 | 0.0066 | 0.5265 | 0.8451 | 0.1544 | 0.1655 | empatou (-0.0026) | - | - | - |
| trial0 | 0.5378 | 0.0069 | 0.5291 | 0.8449 | 0.1560 | 0.1651 | - | - | - | - |
| g_b3_d64 | 0.5375 | 0.0062 | 0.5254 | 0.8446 | 0.1551 | 0.1648 | empatou (-0.0036) | - | - | - |
| g_b1_d64 | 0.5368 | 0.0068 | 0.5297 | 0.8404 | 0.1603 | 0.1700 | empatou (+0.0006) | - | - | - |
| g_b2_d192 | 0.5368 | 0.0068 | 0.5301 | 0.8458 | 0.1546 | 0.1690 | empatou (+0.0010) | - | - | - |
| r_l1_1e-6 | 0.5365 | 0.0068 | 0.5255 | 0.8448 | 0.1528 | 0.1652 | empatou (-0.0035) | - | - | - |
| s_r_drop_medio_ks_p32 | 0.5358 | 0.0065 | 0.5269 | 0.8453 | 0.1577 | 0.1700 | empatou (-0.0022) | empatou (-0.0037) | - | - |
| s_trial0_perda_p32 | 0.5351 | 0.0072 | 0.5250 | 0.8444 | 0.1528 | 0.1653 | empatou (-0.0041) | empatou (-0.0041) | - | - |
| s_trial0_perda_p64 | 0.5351 | 0.0072 | 0.5250 | 0.8444 | 0.1528 | 0.1653 | empatou (-0.0041) | empatou (-0.0041) | - | - |
| s_r_drop_medio_ks_p64 | 0.5317 | 0.0062 | 0.5253 | 0.8445 | 0.1541 | 0.1693 | empatou (-0.0037) | empatou (-0.0053) | - | - |

## gradient_boosting: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | vs_optuna | KS teste |
|---|---|---|---|---|---|---|---|---|---|---|
| sem_over | 0.5496 | 0.0075 | 0.5426 | 0.8474 | 0.1324 | 0.1343 | ganhou (+0.0133) | - | empatou (+0.0037) | - |
| tres_features | 0.5488 | 0.0064 | 0.5414 | 0.8460 | 0.1554 | 0.1630 | empatou (+0.0121) | - | empatou (+0.0025) | - |
| minerado **(adotado)** | 0.5481 | 0.0066 | 0.5443 | 0.8463 | 0.1548 | 0.1621 | - | empatou (+0.0054) | - | 0.5382 |
| optuna | 0.5457 | 0.0068 | 0.5389 | 0.8469 | 0.1558 | 0.1641 | empatou (+0.0096) | - | - | - |
| final | 0.5457 | 0.0068 | 0.5389 | 0.8469 | 0.1558 | 0.1641 | empatou (+0.0096) | - | - | 0.5423 |
| trial0 | 0.5346 | 0.0065 | 0.5293 | 0.8439 | 0.1324 | 0.1595 | - | - | - | - |

## kan: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | KS teste |
|---|---|---|---|---|---|---|---|---|---|
| minerado **(adotado)** | 0.5577 | 0.0055 | 0.5529 | 0.8465 | - | 0.1342 | - | empatou (+0.0054) | 0.5523 |
| adotado | 0.5547 | 0.0060 | 0.5475 | 0.8446 | - | 0.1351 | - | - | - |

## mitra: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | vs_optuna | vs_trial0_float32 | KS teste |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tres_features | 0.5531 | 0.0060 | 0.5360 | 0.8485 | - | 0.1376 | empatou (-0.0034) | - | empatou (-0.0029) | - | - |
| minerado **(adotado)** | 0.5519 | 0.0063 | 0.5424 | 0.8486 | - | 0.1356 | - | empatou (+0.0035) | - | - | 0.5546 |
| optuna | 0.5519 | 0.0060 | 0.5389 | 0.8478 | - | 0.1377 | empatou (-0.0005) | - | - | - | - |
| final | 0.5519 | 0.0060 | 0.5389 | 0.8478 | - | 0.1377 | empatou (-0.0005) | - | - | - | - |
| trial0_float32 | 0.5514 | 0.0066 | 0.5401 | 0.8505 | - | 0.1572 | - | - | - | - | - |
| trial0_float16 | 0.5505 | 0.0066 | 0.5394 | 0.8505 | - | 0.1572 | - | - | - | empatou (-0.0007) | - |
| com_over | 0.5505 | 0.0061 | 0.5355 | 0.8464 | - | 0.1489 | empatou (-0.0039) | - | empatou (-0.0034) | - | - |

## mlp: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | vs_base | vs_referencia | KS teste |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m7_triagem **(adotado)** | 0.5536 | 0.0051 | 0.5440 | 0.8476 | 0.1552 | 0.1625 | ganhou (+0.0171) | - | empatou (-0.0007) | - | 0.5414 |
| s6_rmsprop_ks_p50 | 0.5530 | 0.0060 | 0.5447 | 0.8455 | 0.1573 | 0.1625 | ganhou (+0.0178) | - | empatou (+0.0005) | - | 0.5463 |
| slides_otim_rmsprop | 0.5522 | 0.0059 | 0.5442 | 0.8464 | 0.1568 | 0.1616 | ganhou (+0.0173) | empatou (+0.0041) | - | - | - |
| slides_otim_adadelta | 0.5521 | 0.0053 | 0.5397 | 0.8476 | 0.1552 | 0.1625 | ganhou (+0.0128) | empatou (-0.0004) | - | - | - |
| slides_ativ_logistica | 0.5520 | 0.0050 | 0.5412 | 0.8477 | 0.1554 | 0.1621 | ganhou (+0.0143) | empatou (+0.0012) | - | - | - |
| fase4 | 0.5520 | 0.0047 | 0.5401 | 0.8479 | 0.1543 | 0.1631 | ganhou (+0.0131) | - | - | empatou (+0.0063) | 0.5447 |
| m7_top3 | 0.5519 | 0.0051 | 0.5415 | 0.8485 | 0.1314 | 0.1337 | ganhou (+0.0146) | - | empatou (-0.0032) | - | - |
| s6_fase4_ks_p30 | 0.5518 | 0.0063 | 0.5481 | 0.8451 | 0.1577 | 0.1632 | ganhou (+0.0212) | - | empatou (+0.0080) | - | - |
| slides_perda_mse | 0.5517 | 0.0055 | 0.5398 | 0.8474 | 0.1546 | 0.1620 | ganhou (+0.0129) | empatou (-0.0003) | - | - | - |
| s6_fase4_ks_p50 | 0.5514 | 0.0063 | 0.5422 | 0.8459 | 0.1567 | 0.1629 | ganhou (+0.0153) | - | empatou (+0.0021) | - | - |
| s6_fase4_ks_p10 | 0.5513 | 0.0062 | 0.5448 | 0.8457 | 0.1569 | 0.1628 | ganhou (+0.0178) | - | empatou (+0.0047) | - | - |
| fase4_over_0.75 | 0.5513 | 0.0054 | 0.5427 | 0.8479 | 0.1536 | 0.1481 | ganhou (+0.0158) | - | - | empatou (+0.0090) | - |
| m7_top2 | 0.5511 | 0.0054 | 0.5427 | 0.8487 | 0.1313 | 0.1336 | ganhou (+0.0158) | - | empatou (-0.0020) | - | - |
| slides_ativ_gelu | 0.5511 | 0.0051 | 0.5382 | 0.8480 | 0.1548 | 0.1622 | ganhou (+0.0113) | empatou (-0.0018) | - | - | - |
| slides_ativ_tanh | 0.5510 | 0.0052 | 0.5422 | 0.8483 | 0.1543 | 0.1617 | ganhou (+0.0153) | empatou (+0.0021) | - | - | - |
| slides_ativ_leaky_relu | 0.5510 | 0.0050 | 0.5394 | 0.8481 | 0.1545 | 0.1623 | ganhou (+0.0124) | empatou (-0.0007) | - | - | - |
| fase3_teste | 0.5510 | 0.0059 | 0.5430 | 0.8444 | 0.1384 | 0.1403 | ganhou (+0.0161) | - | - | empatou (+0.0092) | - |
| s6_rmsprop_perda_p30 | 0.5507 | 0.0057 | 0.5396 | 0.8482 | 0.1536 | 0.1626 | ganhou (+0.0127) | - | empatou (-0.0046) | - | - |
| s6_rmsprop_ks_p30 | 0.5506 | 0.0063 | 0.5467 | 0.8443 | 0.1592 | 0.1636 | ganhou (+0.0198) | - | empatou (+0.0025) | - | - |
| fase4_sem_over | 0.5505 | 0.0057 | 0.5386 | 0.8481 | 0.1305 | 0.1335 | empatou (+0.0116) | - | - | empatou (+0.0048) | - |
| s6_rmsprop_ks_p10 | 0.5503 | 0.0064 | 0.5481 | 0.8447 | 0.1587 | 0.1635 | ganhou (+0.0211) | - | empatou (+0.0039) | - | - |
| optuna | 0.5503 | 0.0066 | 0.5443 | 0.8438 | 0.1372 | 0.1379 | ganhou (+0.0173) | - | - | empatou (+0.0105) | - |
| m7_top1 | 0.5500 | 0.0056 | 0.5431 | 0.8463 | 0.1336 | 0.1347 | ganhou (+0.0162) | - | empatou (-0.0016) | - | - |
| s6_optuna_perda_p30 | 0.5499 | 0.0062 | 0.5457 | 0.8440 | 0.1370 | 0.1377 | ganhou (+0.0188) | - | empatou (+0.0015) | - | - |
| s6_optuna_perda_p50 | 0.5497 | 0.0063 | 0.5441 | 0.8440 | 0.1370 | 0.1377 | ganhou (+0.0172) | - | empatou (-0.0002) | - | - |
| dados_tenure_1 | 0.5495 | 0.0062 | 0.5401 | 0.8475 | 0.1552 | 0.1623 | ganhou (+0.0131) | - | - | empatou (+0.0063) | - |
| slides_otim_sgd | 0.5491 | 0.0055 | 0.5388 | 0.8474 | 0.1555 | 0.1618 | ganhou (+0.0119) | empatou (-0.0013) | - | - | - |
| fase3_val | 0.5488 | 0.0057 | 0.5407 | 0.8454 | 0.1570 | 0.1628 | ganhou (+0.0138) | - | - | empatou (+0.0069) | - |
| s6_fase4_perda_p30 | 0.5486 | 0.0054 | 0.5404 | 0.8480 | 0.1535 | 0.1622 | empatou (+0.0134) | - | empatou (+0.0003) | - | - |
| fase4_over_0.5 | 0.5485 | 0.0056 | 0.5379 | 0.8478 | 0.1439 | 0.1366 | empatou (+0.0110) | - | - | empatou (+0.0041) | - |
| s6_optuna_ks_p50 | 0.5485 | 0.0065 | 0.5409 | 0.8394 | 0.1454 | 0.1455 | empatou (+0.0139) | - | empatou (-0.0034) | - | - |
| s6_rmsprop_perda_p50 | 0.5485 | 0.0050 | 0.5421 | 0.8480 | 0.1527 | 0.1603 | empatou (+0.0152) | - | empatou (-0.0020) | - | - |
| arq_2x16_padrao | 0.5484 | 0.0057 | 0.5408 | 0.8456 | 0.1551 | 0.1635 | empatou (+0.0138) | - | - | empatou (+0.0070) | - |
| arq_2x16_muito_lento | 0.5482 | 0.0059 | 0.5364 | 0.8459 | 0.1538 | 0.1630 | empatou (+0.0094) | - | - | empatou (+0.0026) | - |
| arq_1x32_padrao | 0.5480 | 0.0051 | 0.5345 | 0.8465 | 0.1536 | 0.1623 | empatou (+0.0075) | - | - | empatou (+0.0007) | - |
| arq_2x16_lento | 0.5477 | 0.0058 | 0.5368 | 0.8459 | 0.1536 | 0.1629 | empatou (+0.0098) | - | - | empatou (+0.0030) | - |
| arq_2x64_muito_lento | 0.5476 | 0.0062 | 0.5336 | 0.8460 | 0.1516 | 0.1623 | empatou (+0.0067) | - | - | empatou (-0.0002) | - |
| arq_1x32_lento | 0.5475 | 0.0054 | 0.5349 | 0.8465 | 0.1534 | 0.1623 | empatou (+0.0079) | - | - | empatou (+0.0011) | - |
| s6_fase4_perda_p50 | 0.5475 | 0.0063 | 0.5395 | 0.8479 | 0.1528 | 0.1611 | empatou (+0.0126) | - | empatou (-0.0006) | - | - |
| slides_camadas_2 | 0.5472 | 0.0059 | 0.5360 | 0.8474 | 0.1543 | 0.1612 | empatou (+0.0091) | empatou (-0.0041) | - | - | - |
| arq_2x64_padrao | 0.5471 | 0.0060 | 0.5373 | 0.8459 | 0.1531 | 0.1629 | empatou (+0.0104) | - | - | empatou (+0.0036) | - |
| arq_1x32_muito_lento | 0.5469 | 0.0054 | 0.5339 | 0.8466 | 0.1532 | 0.1622 | empatou (+0.0070) | - | - | empatou (+0.0001) | - |
| arq_1x10_muito_lento | 0.5463 | 0.0059 | 0.5343 | 0.8466 | 0.1555 | 0.1626 | empatou (+0.0073) | - | - | empatou (+0.0005) | - |
| arq_1x10_lento | 0.5461 | 0.0052 | 0.5337 | 0.8469 | 0.1549 | 0.1624 | empatou (+0.0067) | - | - | empatou (-0.0001) | - |
| arq_2x9_muito_lento | 0.5460 | 0.0057 | 0.5349 | 0.8455 | 0.1555 | 0.1625 | empatou (+0.0080) | - | - | empatou (+0.0011) | - |
| arq_3x16_muito_lento | 0.5455 | 0.0057 | 0.5336 | 0.8451 | 0.1537 | 0.1628 | empatou (+0.0067) | - | - | empatou (-0.0002) | - |
| referencia_sem_over | 0.5455 | 0.0054 | 0.5355 | 0.8472 | 0.1314 | 0.1340 | empatou (+0.0086) | - | - | empatou (+0.0017) | - |
| dados_cliente_novo | 0.5454 | 0.0060 | 0.5395 | 0.8461 | 0.1558 | 0.1625 | empatou (+0.0125) | - | - | empatou (+0.0057) | - |
| arq_1x10_padrao | 0.5454 | 0.0051 | 0.5346 | 0.8464 | 0.1553 | 0.1623 | empatou (+0.0076) | - | - | empatou (+0.0008) | - |
| arq_2x64_lento | 0.5451 | 0.0063 | 0.5322 | 0.8459 | 0.1500 | 0.1619 | empatou (+0.0053) | - | - | empatou (-0.0016) | - |
| s6_optuna_ks_p30 | 0.5446 | 0.0067 | 0.5365 | 0.8366 | 0.1503 | 0.1501 | empatou (+0.0095) | - | empatou (-0.0078) | - | - |
| arq_2x9_padrao | 0.5446 | 0.0054 | 0.5342 | 0.8456 | 0.1547 | 0.1621 | empatou (+0.0073) | - | - | empatou (+0.0004) | - |
| referencia | 0.5445 | 0.0056 | 0.5338 | 0.8466 | 0.1556 | 0.1630 | empatou (+0.0069) | - | - | - | 0.5454 |
| arq_3x16_padrao | 0.5442 | 0.0050 | 0.5329 | 0.8448 | 0.1534 | 0.1631 | empatou (+0.0060) | - | - | empatou (-0.0009) | - |
| dados_delta_preco | 0.5441 | 0.0056 | 0.5337 | 0.8458 | 0.1556 | 0.1633 | empatou (+0.0067) | - | - | empatou (-0.0001) | - |
| arq_2x9_lento | 0.5436 | 0.0056 | 0.5319 | 0.8454 | 0.1545 | 0.1623 | empatou (+0.0050) | - | - | empatou (-0.0019) | - |
| arq_3x16_lento | 0.5428 | 0.0054 | 0.5321 | 0.8446 | 0.1523 | 0.1625 | empatou (+0.0051) | - | - | empatou (-0.0017) | - |
| trial0 | 0.5391 | 0.0066 | 0.5269 | 0.8417 | 0.1588 | 0.1662 | - | - | - | - | - |
| s6_optuna_ks_p10 | 0.5366 | 0.0075 | 0.5323 | 0.8324 | 0.1568 | 0.1563 | empatou (+0.0054) | - | empatou (-0.0119) | - | - |
| dados_sem_criadas | 0.5360 | 0.0065 | 0.5282 | 0.8432 | 0.1566 | 0.1649 | empatou (+0.0013) | - | - | empatou (-0.0056) | - |
| dados_sem_escala | 0.5254 | 0.0079 | 0.5295 | 0.8359 | 0.1688 | 0.1764 | empatou (+0.0026) | - | - | empatou (-0.0043) | - |

## stab: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | KS teste |
|---|---|---|---|---|---|---|---|---|---|
| minerado **(adotado)** | 0.5338 | 0.0071 | 0.5316 | 0.8456 | - | 0.1615 | - | empatou (+0.0097) | 0.5346 |
| adotado | 0.5280 | 0.0057 | 0.5219 | 0.8406 | - | 0.1655 | - | - | - |

## tabkan: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | KS teste |
|---|---|---|---|---|---|---|---|---|---|
| minerado **(adotado)** | 0.5453 | 0.0058 | 0.5363 | 0.8466 | - | 0.1585 | - | empatou (+0.0059) | 0.5542 |
| adotado | 0.5357 | 0.0046 | 0.5303 | 0.8440 | - | 0.1606 | - | - | - |

## tabpfn_v2: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | KS teste |
|---|---|---|---|---|---|---|---|---|---|
| minerado **(adotado)** | 0.5553 | 0.0068 | 0.5437 | 0.8494 | - | 0.1329 | - | empatou (+0.0010) | 0.5476 |
| adotado | 0.5510 | 0.0059 | 0.5428 | 0.8495 | - | 0.1329 | - | - | - |

## xgboost: todas as versoes (maior KS do placar primeiro)

| Versao | KS placar | ep | KS OOF | AUROC OOF | MSE treino | MSE val | vs trial 0 | vs_adotado | vs_optuna | KS teste |
|---|---|---|---|---|---|---|---|---|---|---|
| tres_features | 0.5497 | 0.0061 | 0.5397 | 0.8454 | 0.1567 | 0.1639 | ganhou (+0.0207) | - | empatou (+0.0007) | - |
| sem_over | 0.5489 | 0.0066 | 0.5396 | 0.8485 | 0.1316 | 0.1338 | ganhou (+0.0206) | - | empatou (+0.0006) | - |
| optuna | 0.5471 | 0.0067 | 0.5390 | 0.8471 | 0.1561 | 0.1640 | ganhou (+0.0200) | - | - | - |
| final **(adotado)** | 0.5471 | 0.0067 | 0.5390 | 0.8471 | 0.1561 | 0.1640 | ganhou (+0.0200) | - | - | 0.5426 |
| minerado | 0.5469 | 0.0062 | 0.5398 | 0.8459 | 0.1559 | 0.1629 | - | empatou (+0.0008) | - | - |
| trial0 | 0.5157 | 0.0057 | 0.5190 | 0.8390 | 0.0973 | 0.1550 | - | - | - | - |

Diferencas de KS menores que uns 0,01 ficam dentro do ruido do placar: veja o veredito antes de dizer que algo melhorou.
