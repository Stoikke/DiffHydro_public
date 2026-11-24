# Rapport de validation RT / chimie

Date de campagne : 24 novembre 2026 (Europe/Paris)
Branche : `validation/stromgren-coupled-suite`
Point de départ : `b7fdd1d` (`Coupling_gas_photons`)

## Ce qui a été fait

- Création d’un pilote unique `examples/RT/stromgren_campaign.py`.
  Il compare la configuration historique (`original`) et la configuration
  corrigée (`corrected`) avec des paramètres identiques et archive l’état
  final, l’historique, les métriques JSON et une figure.
- Ajout de diagnostics 3-D testés pour `Rx`, `Ry`, `Rz`, l’asymétrie relative,
  `R50` et le rayon équivalent en volume.
- Correction de l’exécution directe de la suite de chimie et du diagnostic
  RHD, sans nécessiter une installation editable du paquet. Les deux scripts
  acceptent maintenant un répertoire de sortie explicite.
- Exécution et archivage de la suite de chimie CPU complète (9 diagnostics),
  de 9 campagnes Stromgren CPU, et d’un cas 3-D hydro–chimie–RT non homogène.
- Ajout d’un test de budget global sur 24 pas pour l’invariant
  `photons + HII + recombinaisons cumulées` en cas B. Cette forme est la
  bonne conservation : les recombinaisons cas B sont un puits physique de
  `photons + HII` si elles ne sont pas transportées comme photons diffus.
- Raccordement du point d’entrée public
  `diffhydro.physics.radiative_transfer.StellarRadiationForce` à
  l’implémentation validée. Le chemin ancien pouvait sélectionner une classe
  obsolète différente de celle validée par la chimie.
- Correction du chemin source minimal de cette classe (`n_cons` absent), de
  l’API d’injection 3-D testée, des flux par blocs et de l’export de
  `EOSProjectionForce`.
- Réparation des conversions d’unités : vitesse de la lumière déclarée,
  métadonnées persistées, alias de dimension et thermodynamique calculée en
  unités code pour éviter les intermédiaires cgs float32 sous-flux.
- Suppression de `diffhydro/physics/fraction_xHII_force_fixed.txt`, note de
  patch périmée, non exécutable et non référencée.

## Définition officielle du rayon

La référence de rapport est le **rayon équivalent en volume** :

```text
R_V = [3 / (4 pi) * integral(x_HII dV)]^(1/3)
```

Il correspond directement au nombre total d’atomes H ionisés, donc à la
relation analytique de Strömgren. Le rayon `R50` est le croisement interpolé
de `x_HII = 0.5` sur les six demi-axes ; `Rx`, `Ry`, `Rz` sont les moyennes
des paires opposées. `R50` sert à suivre l’épaisseur/forme du front mais ne
remplace pas `R_V` pour la comparaison analytique.

L’asymétrie relative est `(max(Ri) - min(Ri)) / mean(Ri)`.

## Résultats Stromgren CPU

Cas commun : hydrogène pur, `n_H=1e-3 cm^-3`, `T=1e4 K`,
`Q=5e48 photons/s`, cas B, gaz statique isotherme et limiteur VANLEER, jusqu’à
`0.10 t_rec`. Les données brutes se trouvent sous
`validation_results/raw/2026-11-24/`; le tableau complet versionné est
`validation_results/stromgren_cpu_2026-11-24.csv`.

| Variante / balayage | N | CFL | c_red/c | erreur finale R_V | Rx=Ry=Rz ? | asymétrie |
|---|---:|---:|---:|---:|---|---:|
| historique | 16 | .10 | .020 | 0.0293 % | oui | 0 |
| corrigée, référence | 16 | .10 | .020 | 0.0507 % | oui | 0 |
| corrigée | 24 | .10 | .020 | 0.6709 % | oui | 0 |
| corrigée | 32 | .10 | .020 | 0.8037 % | oui | 1.40e-16 |
| pas de temps fin | 16 | .05 | .020 | 0.0504 % | oui | 0 |
| pas de temps large | 16 | .20 | .020 | 0.0516 % | oui | 0 |
| RSLA limite | 16 | .10 | .002 | 3.8418 % | oui | 0 |
| RSLA intermédiaire | 16 | .10 | .005 | 1.3510 % | oui | 0 |
| RSLA sûre | 16 | .10 | .010 | 0.4319 % | oui | 0 |

La campagne ne montre pas de gain monotone avec `N` sur ce très court
balayage : l’échantillonnage de la source gaussienne et le front discret
restent importants. Elle montre en revanche clairement que `c_red=0.002c`
est trop proche de la vitesse initiale du front (marge 1.33) et doit être
évité pour ce cas. `0.01c` ou `0.02c` est le choix validé ici.

Pour la référence corrigée `N=16`, `R_V=7.5998e21 cm` et
`R50=Rx=Ry=Rz=7.5589e21 cm`. La différence est attendue : ces métriques ne
mesurent pas la même intégrale/surface.

## Chimie CPU

La suite complète a 9/9 PASS : recombinaison, photoionisation, conservation
photon–ion, équilibre photo-recombinaison, ionisation collisionnelle,
photochauffage, refroidissement, cas A/B et thermo-ionisation. Le récapitulatif
versionné est `validation_results/chemistry_cpu_2026-11-24.csv`; les courbes
et trajectoires complètes sont dans `raw/`.

Points notables :

- erreur de conservation photon–ion : `1.53e-9` (tolérance 1e-2) ;
- refroidissement : erreur énergétique `3.29e-14` (tolérance 5e-2) ;
- thermo-ionisation/BDF : erreur finale `4.13 %` (tolérance 5 %).

## Cas RHD non homogène

Le diagnostic `supernova_full_physics_diagnostic.py` a tourné en 3-D sur
`12^3` cellules, 16 pas de `dt=1e-3`, avec explosion thermique centrale,
paquet de photons, transport M1, photoionisation, photochauffage,
recombinaison et refroidissement. Il ne s’agit donc pas du cas homogène
Stromgren. Toutes les grandeurs restent finies :

- `rho` final : `[0.998964, 1.000117]` ;
- vitesse maximale finale : `2.901e-2` (non nulle) ;
- `x_HII,max` final : `0.99912` ;
- photons totaux : `310.14 -> 248.16` ;
- température maximale finale : `2.148e8 K`.

Le récapitulatif est
`validation_results/rhd_nonhomogeneous_cpu_2026-11-24.csv`.

## Tests automatisés

- 60 tests généraux CPU : **PASS** (Sedov et turbulence exclus dans cette
  commande) ;
- 6 tests turbulence CPU : **PASS** ;
- sous-suite RT/chimie/Stromgren : **PASS**, 43 tests ;
- collecte complète : 68 tests collectés, sans erreur de collecte.

Les deux tests Sedov à maillage jusqu’à `100^3` et 100–200 pas n’ont pas été
menés à terme sur cet hôte CPU. Les sources indiquent elles-mêmes un coût
d’environ une minute sur GPU. Ils ne sont donc **pas validés**, mais ne sont
pas des échecs numériques observés.

## GPU, multi-groupes et hélium

La validation GPU est **non exécutée**, non pas réussie : JAX retourne
`CUDA_ERROR_NO_DEVICE` et `nvidia-smi` ne voit aucun pilote/dispositif. La
commande GPU est la même campagne sans `CUDA_VISIBLE_DEVICES=''`; elle doit
être lancée sur une machine CUDA et comparée aux CSV CPU archivés.

Le transport actuel ne porte qu’un groupe de photons (`N, Fx, Fy, Fz`) et la
chimie est H-only. Une extension multi-groupes/He n’est donc pas déclarée
fonctionnelle. Elle exige d’abord une dimension de groupe dans l’état RT,
des sections efficaces/énergies moyennes par groupe, les espèces HI/HII,
HeI/HeII/HeIII, les électrons et un budget photon–ion global étendu. Aucun
résultat He ou multi-groupe ne doit être interprété à partir de cette branche.

## État final honnête

Fonctionnel et exécuté : campagnes Stromgren CPU, géométrie/isotropie,
chimie H complète CPU, conservation multi-pas, RHD non homogène, archives,
tests unitaires et intégration listés ci-dessus.

Non validé ici : GPU, Sedov grand maillage sur CPU, transport multi-groupes
et chimie hélium. Les limites sont des limites de capacité/fonctionnalité,
pas des succès implicites.
