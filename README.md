# Bellevu mirror — publication D1 via GitHub Actions

Ce dépôt contient uniquement le nécessaire pour alimenter la base D1 du miroir
Cloudflare (`bellevu-screener-free`) depuis GitHub Actions, sans aucun processus
local permanent :

- `signal_desk/` : modules de calcul (paires, Yahoo/OKX, analyse technique, volatilité) ;
- `cloudflare-free/publish.py` : publieur D1 (API REST) ;
- `.github/workflows/publish-snapshots.yml` : snapshots screener + volatilité toutes les 5 min ;
- `.github/workflows/publish-details.yml` : détails des 99 paires toutes les 30 min (~2 min d'exécution).

Aucune clé n'est dans le dépôt : les identifiants Cloudflare sont stockés dans les
**secrets GitHub Actions**.

## Mise en route

1. Créer un dépôt **public** sur GitHub (ex. `bellevu-mirror`) — les minutes Actions
   sont gratuites et illimitées sur les dépôts publics (recommandé : ~288 exécutions/jour
   de snapshots).
2. Pousser ce dossier vers ce dépôt :
   ```powershell
   cd C:\Users\USER\Desktop\Projets\bellevu-mirror
   git remote add origin https://github.com/<votre-compte>/bellevu-mirror.git
   git push -u origin main
   ```
3. Dans le dépôt GitHub → **Settings → Secrets and variables → Actions**, créer :
   - `CLOUDFLARE_API_TOKEN`
   - `CLOUDFLARE_ACCOUNT_ID`
   - `CLOUDFLARE_D1_DATABASE_ID`
4. Onglet **Actions** → lancer une fois manuellement chaque workflow avec
   **Run workflow** (`Bellevu mirror — snapshots` puis `Bellevu mirror — détails par paire`)
   pour vérifier les logs et remplir immédiatement les données.
5. Contrôler :
   ```powershell
   curl.exe -s https://bellevu-screener-free.krang229.workers.dev/api/health
   ```

## Notes

- GitHub Actions peut retarder les crons planifiés (souvent 1 à 15 min aux heures de
  pointe) ; les données affichent alors l'heure de dernière publication (`published_at`).
- Les workflows utilisent `workflow_dispatch` : relance possible à tout moment à la main.
- Le dépôt public ne contient aucune donnée sensible ; ne jamais y ajouter `.env`.
