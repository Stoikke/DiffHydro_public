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

## Sedov 3-D à grand maillage sur GPU

Le diagnostic réel a été exécuté dans `jax-gpu` sur une grille `100^3`, avec
l’initialisation ponctuelle `diffhydro.prob_gen.sedov` et le schéma
MOL + HLLC (vitesse Rusanov) + MUSCL3/SUPERBEE. L’enquête a trouvé deux erreurs
d’échelle dans les campagnes initiales :

- `sedov()` calculait l’énergie volumique avec un volume de cellule
  `(1/N)^3`, mais le flux et l’hydrodynamique utilisaient leur valeur par
  défaut `dx=1`, au lieu de `dx=0.01`. La campagne emploie désormais la même
  largeur de cellule physique dans `ConvectiveFlux` et `hydro`.
- Le temps caractéristique de Sedov omettait la densité ambiante. Pour la
  loi 3-D `R = 1.15 (E/rho)^(1/5) t^(2/5)`, il faut
  `t = sqrt((R/1.15)^5 rho/E)`. Il vaut maintenant `6.0720e-6` pour les
  paramètres de cette campagne, et non `1.9201e-5`.

Les anciennes sorties à 100 et 500 pas sont conservées pour audit, mais leurs
temps physiques et fractions de temps caractéristique ne sont pas valides :
le solveur traitait `dx` comme 1. Une comparaison à 2000 pas confirme que
corriger `dx` réduit les temps enregistrés d’un facteur 100 sans modifier
sensiblement l’état par pas. Ainsi, les 500 pas précédemment présentés comme
`25.4 %` du temps caractéristique ne représentaient en fait qu’environ
`0.80 %` après correction combinée de `dx` et de la densité.

Avec l’échelle corrigée, les résultats GPU sont :

| Pas | `t/t_char` | Rayon densité axe / diagonale face / diagonale cube [cellules] | Variation relative masse / énergie |
|---:|---:|---:|---:|
| 2 000 | `4.92 %` | `13.50 / 12.25 / 11.75` | `9.71e-16 / 1.12e-15` |
| 6 000 | `20.62 %` | `21.75 / 21.00 / 21.00` | `1.67e-15 / 1.68e-15` |
| 16 000 | `74.05 %` | `34.75 / 34.75 / 34.50` | `1.94e-15 / 2.61e-15` |
| 22 000 | `112.26 %` | `40.75 / 40.75 / 40.75` | `1.94e-15 / 2.61e-15` |

Le run de 22 000 pas atteint et dépasse légèrement le temps caractéristique
(`t=6.8167e-6`, soit `112.26 %` de `t_char`). Au seuil `rho = 1.1 rho_amb`,
un échantillonnage du front dans 2 000 directions donne un coefficient de
variation radial de `0.00412` (`0.41 %`) et un intervalle de rayon
`40.25–41.25` cellules. Les tranches de densité et pression sont quasi
circulaires : le contour en losange des premiers pas est donc principalement
un front trop peu développé sur une grille cartésienne, aggravé par
l’incohérence d’échelle physique. Le champ de vitesse conserve une croix
alignée sur la grille, donc une anisotropie locale du schéma reste visible
même lorsque le front de choc lui-même est presque sphérique. Les anciennes
coupes étaient aussi décentrées : la cellule source est `(49,49,49)` et le
plan/centre de mesure est maintenant placé sur cette source.

La campagne couvrant le temps caractéristique, ses instantanés, quatre GIFs
(`density`, `pressure`, `speed`, `total_energy`), figures et métriques sont
dans `validation_results/raw/2026-11-24-gpu/sedov_3d_N100_tchar_final/`.
Le run corrigé de 16 000 pas est dans
`validation_results/raw/2026-11-24-gpu/sedov_3d_N100_long/`; celui de 6 000
pas est dans
`validation_results/raw/2026-11-24-gpu/sedov_3d_N100_dxconsistent_steps6000/`.
Le récapitulatif CSV marque explicitement les anciennes lignes comme non
valides pour l’échelle physique et inclut les campagnes corrigées.

Le test automatisé `test_shapes_MOL` à `100^3` utilise un blob thermique
gaussien (`make_gaussian_blob`), pas l’initialisation ponctuelle Sedov.
Un test de régression vérifie maintenant aussi la dépendance correcte du
temps caractéristique à la densité ambiante. Les figures/GIFs Sedov
constituent le contrôle visuel de l’explosion ponctuelle.

## GPU, multi-groupes et hélium

La validation GPU a été exécutée dans l’environnement Conda `jax-gpu`
(Python 3.11.14, JAX 0.9.2, NVIDIA GeForce RTX 5070, CUDA 13.0). Le backend
JAX est bien `gpu`. Les jobs ont été exécutés séquentiellement avec
`XLA_PYTHON_CLIENT_PREALLOCATE=false` : plusieurs processus JAX GPU simultanés
ont d’abord épuisé la mémoire disponible, mais les exécutions séquentielles
ont réussi.

La campagne Stromgren GPU a comparé `original` et `corrected` avec les mêmes
paramètres (`N=16`, CFL `0.10`, RSLA `0.020`, `0.10 t_rec`, 2336 pas). Les
deux variantes ont `Rx=Ry=Rz`, une asymétrie nulle et une erreur inférieure à
`0.051 %` sur `R_V`. Les résultats GPU correspondent aux résultats CPU à la
précision numérique des métriques :

| Variante GPU | `R_V` [cm] | Erreur finale `R_V` | `R50=Rx=Ry=Rz` [cm] | Asymétrie |
|---|---:|---:|---:|---:|
| historique | `7.5937581e21` | `0.02933 %` | `7.6374528e21` | 0 |
| corrigée | `7.5998369e21` | `0.05070 %` | `7.5588679e21` | 0 |

La suite de chimie GPU complète est **9/9 PASS**. Les 43 tests ciblés
Stromgren/RT/chimie passent également sur GPU, comme sur CPU (**43/43 PASS**
sur chaque backend). Le budget global photon–ion–recombinaisons multi-pas est
donc passé sur CPU et GPU. Le cas couplé non homogène RHD–chimie–RT a aussi
été exécuté sur GPU en `12^3` cellules et 16 pas ; les grandeurs sont finies,
la vitesse maximale finale est `2.901e-2`, `x_HII,max=0.99912` et le total
de photons évolue de `310.14` à `248.16`.

Les nouveaux récapitulatifs sont `validation_results/chemistry_gpu_2026-11-24.csv`,
`validation_results/stromgren_gpu_2026-11-24.csv`,
`validation_results/rhd_nonhomogeneous_gpu_2026-11-24.csv` et
`validation_results/manifest_gpu_2026-11-24.json`. Les états complets,
historiques et figures sont conservés dans
`validation_results/raw/2026-11-24-gpu/`.

Le transport actuel ne porte qu’un groupe de photons (`N, Fx, Fy, Fz`) et la
chimie est H-only. Une extension multi-groupes/He n’est donc pas déclarée
fonctionnelle. Elle exige d’abord une dimension de groupe dans l’état RT,
des sections efficaces/énergies moyennes par groupe, les espèces HI/HII,
HeI/HeII/HeIII, les électrons et un budget photon–ion global étendu. Aucun
résultat He ou multi-groupe ne doit être interprété à partir de cette branche.

## État final honnête

Fonctionnel et exécuté : campagnes Stromgren CPU/GPU, géométrie/isotropie,
chimie H complète CPU/GPU, conservation multi-pas CPU/GPU, RHD non homogène
CPU/GPU, archives, tests unitaires et intégration listés ci-dessus.

Non validé ici : comparaison complète du profil Sedov à une solution
analytique, transport multi-groupes et chimie hélium. La campagne Sedov
`100^3` corrigée atteint `112.26 %` du temps caractéristique ; l’enveloppe du
choc est quasi sphérique, avec une croix persistante dans le champ de vitesse.
Les balayages de résolution, CFL et RSLA archivés restent les campagnes CPU
du tableau ci-dessus ; la comparaison GPU couvre les deux variantes Stromgren
au point de référence commun.
