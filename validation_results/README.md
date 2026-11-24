# Archives de validation RT

Les CSV et manifestes au niveau de ce répertoire sont les résultats compacts
à examiner et versionner. Les champs 3-D, séries temporelles complètes et
figures de la même campagne sont archivés localement dans `raw/`, ignoré par
Git pour ne pas alourdir l’historique.

La commande reproductible est :

```bash
python examples/RT/archive_validation_results.py \
  --raw validation_results/raw/<date> --archive validation_results \
  --label <date> --gpu-status '<statut>'
```

Le rayon de référence dans les campagnes Stromgren est le rayon équivalent en
volume, obtenu par l’intégrale de `x_HII`. `R50`, `Rx`, `Ry` et `Rz` sont des
diagnostics secondaires de la surface `x_HII = 0.5`.
