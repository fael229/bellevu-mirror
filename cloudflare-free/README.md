# Bellevu Screener — Cloudflare Free (miroir D1 + Worker JS)

Hébergement du screener Bellevu (99 marchés) et de l'onglet Volatilité FX (98 paires)
sur un **compte Cloudflare gratuit**, sans Worker Python payant :

- **Worker JavaScript minimal** (`src/worker.js`, 5,65 KiB / **1,65 KiB gzip** mesuré au
  `wrangler deploy --dry-run`) : il ne calcule rien, il sert les assets statiques et
  renvoie le texte JSON stocké dans D1 (aucun `JSON.parse` côté Worker) ;
- **Static Assets** : les 9 fichiers de `../signal_desk/web` sont servis tels quels
  (`/screener`, `/volatility`, `/static/*`) ;
- **D1 Free** : snapshots et détails stockés dans `app_state` (`screener_snapshot`,
  `volatility_snapshot`, `health_summary`) et `analysis_cache` (détail par paire) ;
- **Publieur Python** (`publish.py`) : tourne sur la machine de l'opérateur (ou dans
  GitHub Actions) avec les services `signal_desk`, calcule les snapshots et les pousse
  dans D1 via l'API REST.

Ce dossier est indépendant de `cloudflare/` (ancienne variante Worker Python, qui exige
le plan Paid). Le dossier `cloudflare/` reste inchangé et fonctionnel pour le Paid.

## Contenu

| Fichier | Rôle |
| --- | --- |
| `wrangler.jsonc` | Worker JS `bellevu-screener-free`, assets `../signal_desk/web` (binding `ASSETS`), binding D1 `DB`, `run_worker_first: ["/", "/api/*", "/static/*"]`, sans cron |
| `src/worker.js` | Routes : `/` → 307 `/screener`, assets, `/static/*`, `/api/screener`, `/api/volatility`, `/api/analysis?symbol=`, `/api/health`, refresh miroir |
| `schema.sql` | Tables D1 `app_state` et `analysis_cache` (identiques au Worker Python) |
| `publish.py` | Publieur Python : snapshots + détails, mode REST D1 ou SQLite local, `--once` / `--loop` |
| `github-workflows/publish-snapshots.yml` | Workflow GitHub Actions optionnel (cron 5 min) à copier dans un dépôt propre à l'opérateur |
| `github-workflows/publish-details.yml` | Workflow GitHub Actions optionnel (détails toutes les 30 min) |
| `.gitignore` | Ignore `.wrangler/`, `.env`, `.dev.vars`, `*.sqlite`, `__pycache__/` |

Les fichiers web ne sont pas dupliqués : `assets.directory` pointe sur `../signal_desk/web`.
Les pages `/screener` et `/volatility` sont servies directement par les assets ;
`/static/<fichier>` est réécrit par le Worker vers `env.ASSETS`.

## Routes du Worker

| Route | Méthode | Réponse |
| --- | --- | --- |
| `/` | GET | `307` → `/screener` |
| `/screener`, `/volatility` | GET | pages statiques (assets) |
| `/static/<fichier>` | GET | asset réécrit (nom validé `[A-Za-z0-9._-]+`, pas de `..`) |
| `/favicon.ico` | GET | `204` |
| `/api/screener` | GET | texte JSON de `app_state['screener_snapshot']` + `"started":false,"mirror":true` (concaténés, sans parse ; `503` si pas encore publié) |
| `/api/screener/refresh` | POST | même payload + `"started":false,"mirror":true` (ajoutés par concaténation, sans parse) |
| `/api/volatility` | GET | texte JSON de `app_state['volatility_snapshot']` + `"started":false,"mirror":true` |
| `/api/volatility/refresh` | POST | même payload + `"started":false,"mirror":true` |
| `/api/analysis?symbol=` | GET | `analysis_cache.payload` pour le symbole (`400` sans `symbol`, `404` si absent) |
| `/api/health` | GET | `app_state['health_summary']` + `server_time` |
| `/api/*` inconnu | — | `404` JSON |

Le front (`signal_desk/web/screener.js` et `volatility.js`) affiche le mode miroir quand
`mirror:true` / `started:false` : libellé « Flux miroir », cadence de publication et
message au clic sur Rafraîchir. En local (`signal_desk.server`), ces champs n'existent
pas et l'affichage reste inchangé.

## Limites du plan gratuit respectées

| Limite | Valeur Free | Utilisation du miroir |
| --- | --- | --- |
| Taille du script Worker | 3 MiB gzip | **1,65 KiB gzip** (5,65 KiB brut, 1 module JS) |
| CPU par invocation | 10 ms | ~1 ms : 1 requête D1 + concaténation de texte, aucune boucle |
| Requêtes Worker / jour | 100 000 | pages + polls API (~4 320 req/jour par onglet ouvert à 20 s) |
| D1 écritures / jour | 100 000 lignes | ~10 500 : 288 cycles snapshots (3 écritures `app_state`) + 96 passages détails (99 lignes) |
| D1 lectures / jour | 5 000 000 lignes | 1 ligne par appel API ; ~4 320/jour par onglet |
| Taille base D1 | 500 Mo | ~2,1 Mo mesuré (3 clés `app_state` 149 593 o + 99 détails 1 969 219 o) |
| Taille ligne / chaîne | 2 Mo | snapshot screener **86 268 o**, volatilité **62 892 o**, détail ~19 Ko |
| Longueur requête SQL | 100 Ko | requêtes préparées (`?`) : SQL < 300 o, payload en paramètre lié |

Aucune clé secrète dans le Worker ni dans le dépôt : le jeton Cloudflare reste dans
l'environnement local (`.env` ignoré) ou dans les secrets GitHub.

## Prérequis

- Node.js / `npx` (Wrangler 4.177.0 validé).
- Python du dépôt : `.venv\Scripts\python.exe` avec `httpx` et `numpy` (déjà présents).
- Un compte Cloudflare **gratuit** (aucune carte, aucun plan Paid).

## Déploiement (une fois le compte/token disponible)

1. Créer la base D1 et noter le `database_id` :

   ```powershell
   cd cloudflare-free
   npx wrangler d1 create bellevu-screener-free
   ```

   Reporter le `database_id` dans `wrangler.jsonc` (champ
   `d1_databases[0].database_id`, actuellement des zéros).

2. Créer un jeton API Cloudflare (Dashboard → My Profile → API Tokens → Create Token,
   ou template « Edit Cloudflare Workers » + permission D1) avec :

   - Account → Workers Scripts: Edit
   - Account → D1: Edit
   - Account → Account Settings: Read
   - User → Memberships: Read

   Puis renseigner, dans l'environnement ou dans `cloudflare-free/.env` (ignoré par git) :

   ```dotenv
   CLOUDFLARE_API_TOKEN=...
   CLOUDFLARE_ACCOUNT_ID=...
   CLOUDFLARE_D1_DATABASE_ID=...
   ```

3. Créer les tables à distance (ou laisser `publish.py` le faire au premier passage) :

   ```powershell
   npx wrangler d1 execute bellevu-screener-free --remote --file=./schema.sql
   ```

4. Publier un premier jeu de snapshots (les snapshots d'abord, détails ensuite) :

   ```powershell
   cd ..
   .\.venv\Scripts\python.exe cloudflare-free\publish.py --once
   ```

5. Vérifier le bundle puis déployer :

   ```powershell
   cd cloudflare-free
   npx wrangler deploy --dry-run
   npx wrangler deploy
   ```

   Ouvrir `https://bellevu-screener-free.<sous-domaine>.workers.dev/screener`.
   Vérifier `/api/health`, `/api/screener`, `/api/volatility`,
   `/api/analysis?symbol=EURUSD%3DX`.

6. Faire tourner le publieur en continu :

   ```powershell
   .\.venv\Scripts\python.exe cloudflare-free\publish.py --loop
   ```

   Par défaut : snapshots toutes les **300 s** (screener + volatilité en parallèle),
   détails des 99 paires toutes les **900 s** en tâche de fond. `Ctrl+C` arrête
   proprement. Alternative : Planificateur de tâches Windows avec `--once` toutes les
   5 minutes.

## Publieur `publish.py`

```text
.\.venv\Scripts\python.exe cloudflare-free\publish.py [options]
```

| Option | Effet |
| --- | --- |
| `--once` | un cycle puis sortie (défaut si ni `--once` ni `--loop`) |
| `--loop` | boucle : snapshots toutes les `--interval` s, détails toutes les `--details-interval` s |
| `--no-details` | ignore complètement `analysis_cache` |
| `--details-only` | avec `--once` : ne pousse que les détails |
| `--symbols A,B` | restreint les détails à ces symboles (ex. `EURUSD=X,BTC-USDT`) |
| `--interval` | cadence snapshots en secondes (défaut `300`, minimum 30) |
| `--details-interval` | cadence détails en secondes (défaut `900`, minimum 60) |
| `--details-concurrency` | paires en parallèle pour les détails (défaut `4`) |
| `--d1-local <fichier.sqlite>` | écrit dans une D1 locale Wrangler, sans token |
| `--json` | sortie `--once` en JSON compact |

Stockage :

- sans `--d1-local` : API REST D1
  `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/d1/database/{database_id}/query`
  avec `{"sql": "...", "params": [...]}` (retry 4 tentatives avec backoff sur 429/5xx/réseau) ;
- avec `--d1-local` : SQLite standard (tests hors ligne).

Formats écrits :

- `app_state['screener_snapshot']` : payload exact de `ScreenerService.screener_payload()`
  (99 lignes, `refresh_interval_s` = intervalle publieur) ;
- `app_state['volatility_snapshot']` : payload exact de `VolatilityService.payload()`
  (98 lignes triées vol. 1 h décroissante) ;
- `app_state['health_summary']` : `{ok, service, mode, published_at, interval_s,
  details_interval_s, screener:{count,ready,errors,pending,updated_at,snapshot_bytes,scan_ms},
  volatility:{...}, details:{count,updated_at}}` ;
- `analysis_cache` : une ligne par paire (`symbol`, `payload` JSON du détail 5m,
  `updated_at`, `expires_at`).

## Test local complet (sans compte Cloudflare)

```powershell
cd cloudflare-free
npx wrangler d1 execute bellevu-screener-free --local --file=./schema.sql
# trouver le fichier SQLite local :
Get-ChildItem .wrangler\state\v3\d1\miniflare-D1DatabaseObject -Filter *.sqlite | Select-Object FullName
cd ..
.\.venv\Scripts\python.exe cloudflare-free\publish.py --once --d1-local cloudflare-free\.wrangler\state\v3\d1\miniflare-D1DatabaseObject\<hash>.sqlite
cd cloudflare-free
npx wrangler dev --port 8798 --ip 127.0.0.1
```

## Mesures locales (29/12/2026, wrangler dev 8798)

| Mesure | Valeur |
| --- | --- |
| Cycle screener (99 marchés, 4 en parallèle) | 99/99 prêtes, 0 erreur, **52,0 s**, **86 268 o** |
| Cycle volatilité (98 paires FX) | 98/98 prêtes, 0 erreur, **5,6 s**, **62 892 o** |
| Détails EUR/USD + BTC/USDT | 2/2, 0 erreur, **19,9 s** (BTC ~20 s, EUR/USD ~2 s en parallèle) |
| Détails des 99 marchés (`--details-only`, concurrence 4) | **99/99 publiés, 0 erreur, 102,2 s**, `analysis_cache` 99 lignes, 1 969 219 o au total (18 095–21 035 o par paire) |
| `GET /api/screener` / `POST /api/screener/refresh` | 200, 86 268 / 86 298 o, ~17–19 ms local |
| `GET /api/volatility` / `POST /api/volatility/refresh` | 200, 62 892 / 62 922 o, ~16–24 ms local |
| `GET /api/analysis?symbol=EURUSD%3DX` | 200, 20 338 o, ~15–21 ms local |
| `GET /api/health` | 200, 526 o |
| `wrangler deploy --dry-run` | 9 assets, **5,65 KiB** upload, **1,65 KiB gzip** |
| Playwright (Chrome headless, 1440×1000 + 390×844) | `/`→`/screener`, 99 lignes screener, détail EUR/USD 5 cartes biais VENTE, 98 lignes volatilité (top 3 : 20,27 / 19,48 / 18,57 %), perle → détail, 0 erreur console/page/requête, 0 débordement horizontal |

## GitHub Actions (optionnel)

Les fichiers de `github-workflows/` sont fournis pour un **dépôt propre à l'opérateur**
(contenant `signal_desk/` et `cloudflare-free/` à la racine) :

- copier `github-workflows/publish-snapshots.yml` et
  `github-workflows/publish-details.yml` dans `.github/workflows/` ;
- ajouter les secrets `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`,
  `CLOUDFLARE_D1_DATABASE_ID` (Settings → Secrets and variables → Actions) ;
- dépôt **public** recommandé : minutes illimitées, cron toutes les 5 min gratuit.

GitHub Actions peut retarder les crons (souvent 5–15 min aux heures de pointe) : le mode
`--loop` sur la machine de l'opérateur reste la source la plus fiable et la plus fraîche.

## Notes

- Aucun calcul côté Cloudflare : le coût CPU du Worker est une lecture D1 + renvoi de
  texte. Les 99 marchés et les 98 paires FX sont calculés par `publish.py` avec les
  mêmes services que le serveur local (`ScreenerService._run`, `VolatilityService._run`,
  `ScreenerService._compute_detail`), donc résultats strictement identiques.
- Le publieur réutilise les clients Yahoo/OKX de `signal_desk` (httpx) : pas de clé API
  de marché, mêmes retries et timeouts qu'en local.
- En cas d'échec d'une paire, la ligne passe en `error` (screener/volatilité) ou le
  détail n'est pas mis à jour (le précédent reste servi par D1) ; le cycle suivant
  réessaie.
- Ne pas lancer deux instances `--loop` simultanément sur le même compte : la dernière
  écriture gagne (les snapshots sont remplacés intégralement).
