# Trading Desk IA v2 — salle de marché multi-agents (compte démo)

Bot de trading conçu à partir des recommandations d'un « comité » de quatre spécialistes : un chercheur quantitatif, un stratège macro/fondamental, un directeur des risques et un architecte IA. Il trade des actions américaines, **à l'achat uniquement**, sur un **compte démo Alpaca (argent fictif)**. Le mode démo est forcé dans le code.

> Ce qu'il faut savoir : les études récentes montrent que la plupart des agents IA de trading ne battent pas le S&P 500 sur la durée. Ici, l'IA est un **filtre intelligent** posé sur des signaux quantitatifs documentés, et le bot mesure lui-même s'il apporte de la valeur. Il compare ses résultats au S&P 500 et à une version « quant seul », sans IA.

## Comment il fonctionne

```
 DONNÉES (gratuites)                        SIGNAUX (calculs, pas d'IA)
 Alpaca : cours 2 ans ~120 titres ──┐       momentum 12-1 ajusté du risque, force relative
 Alpaca : barres 15 min, cotations ─┤       résiduelle vs S&P et vs secteur, retour à la
 Alpaca : actualités Benzinga ──────┤──────▶ moyenne en tendance haussière, surprises de
 FRED : 27 séries macro de la Fed ──┤       résultats, volume relatif + VWAP, largeur du
 Finnhub : résultats, analystes, ───┤       marché, bêta, corrélations, climat de marché
           dirigeants, valorisation │                     │
 SEC EDGAR : déclarations 8-K ──────┤          top 8 candidats + positions détenues
 Calendrier Fed / CPI / emploi ─────┘                     ▼
                                     AGENTS IA (Gemini, gratuit)
   Stratège macro ─ Analyste fondamental/événements ─ Analyste actualités
                 Débat : analyste haussier vs vendeur à découvert
                       Gérant de portefeuille (décide)
                   Contrôleur des risques « avocat du diable »
                                         ▼
                 RISK MANAGER (règles fixes, l'IA ne peut rien contourner)
                                         ▼
          Ordres Alpaca (limite + stop-loss) ─▶ Journal SQLite ─▶ Tableau de bord
                                         ▼
                Bilan du soir : l'IA tire des leçons de ses trades
```

### Les agents

| Agent | Rôle | Fréquence | Modèle |
|---|---|---|---|
| Stratège macro | Quadrant croissance/inflation, crédit, taux réels, dollar, courbe du VIX → climat et plafond d'exposition | 1×/jour + si rupture en séance | Gemini 3.8 Flash |
| Analyste fondamental | Résultats à venir, surprises, avis des analystes, achats des dirigeants, alertes SEC | 1×/jour | Gemini 3.5 Flash-Lite |
| Analyste actualités | Nouvelles infos depuis le dernier cycle ; déjà dans le prix ou pas ? | Chaque cycle, s'il y a du nouveau | Flash-Lite |
| Haussier / Baissier | Meilleurs arguments pour et contre chaque candidat, avec preuves | Quand le gérant se réunit | Flash-Lite |
| Gérant | Décide ACHAT / VENTE / CONSERVER + conviction de 1 à 5 | Seulement s'il y a un déclencheur | Gemini 3.8 Flash |
| Contrôleur | Peut bloquer ou réduire un achat, jamais en ajouter | Avant chaque achat | Flash-Lite |
| Bilan | Au plus 3 leçons, chacune appuyée sur au moins 3 trades réels | Après la clôture | Gemini 4 Hydrogen |

**Garde-fous anti-erreurs de l'IA :**

- Les réponses suivent un format imposé et vérifié.
- Une action inventée est rejetée.
- Une décision doit citer au moins 2 preuves qui existent dans les données.
- Les actualités sont nettoyées (aucune « instruction » cachée ne peut passer).
- L'IA ne fixe jamais les prix, quantités ou stops.
- Les quotas gratuits sont suivis : le bot n'en utilise que 70 % et passe sur un modèle de secours quand c'est nécessaire.

### Les règles du risk manager (`config.yaml`)

- **Taille selon le risque.** Chaque trade risque 0,5 % du capital (distance entrée → stop à 2,5 ATR). Ce montant est ajusté selon le climat, la baisse du compte, les événements du jour et la conviction.
- **Plafonds.**
  - 10 % par action (15 % pour un ETF), 10 positions au maximum, 25 % par secteur.
  - Semi-conducteurs : 15 % au maximum. Géants de la tech : 40 % au maximum.
  - Deux actions corrélées à plus de 0,8 : 20 % ensemble.
  - Risque total ouvert : 4 % au maximum. Volatilité du portefeuille : 12 % au maximum.
- **Climat de marché.** L'exposition maximale dépend du climat :

  | Climat | Exposition maximale |
  |---|---|
  | Favorable | 95 % |
  | Mitigé | 60 % |
  | Défensif | 30 %, et seulement SPY/QQQ |

  Le climat est calculé à partir de la position du S&P 500 par rapport à sa moyenne 200 jours, du VIX, de la courbe du VIX et des spreads de crédit.
- **Baisse du compte depuis son plus haut.**

  | Baisse | Effet |
  |---|---|
  | -5 % | Taille divisée par 2 |
  | -8 % | Taille divisée par 4 |
  | -10 % | Plus aucun achat |
  | -15 % | Tout est vendu et le bot s'arrête jusqu'à ton feu vert |

- **Journée.** À -2 %, plus aucun achat. À -3 %, plus aucune décision de l'IA.
- **Événements.**
  - Aucun achat dans les 3 jours de bourse avant une publication de résultats. La position est réduite de moitié la veille.
  - Les jours de Fed, de chiffres d'inflation ou d'emploi, la taille est divisée par 2 et des fenêtres horaires sont bloquées.
- **Sorties.**
  - Un stop-loss est toujours actif chez le courtier.
  - À +1 R, le stop remonte au prix d'achat. Ensuite, il suit le plus haut moins 3 ATR.
  - Un tiers de la position est vendu à +2 R.
  - Sortie automatique après 10 jours sans progrès.
- **Anti-surtrading.** 3 achats par jour au maximum, détention minimale d'1 jour, et 3 à 5 jours d'attente avant de racheter une action vendue.
- **Sécurité.**
  - Fichier `data/KILL` pour tout arrêter.
  - Vérification à 15h50 (heure de New York) que chaque position a son stop.
  - Arrêt des achats si les données sont trop vieilles, si l'IA échoue 3 fois de suite ou si trop d'ordres sont refusés.

## Installation sur le serveur (Dell)

### 1. Les clés (toutes gratuites)

| Service | Ce que c'est | Où |
|---|---|---|
| Alpaca | Courtier américain avec compte démo et API | app.alpaca.markets → compte **Paper** → API Keys |
| Gemini | Le « cerveau » des agents | aistudio.google.com → Get API key |
| FRED | Base de données économiques de la Fed de Saint-Louis | fredaccount.stlouisfed.org → API Keys |
| Finnhub | Résultats d'entreprises, analystes, dirigeants | finnhub.io → Get free API key |
| ntfy (facultatif) | Appli de notifications pour ton téléphone | Appli « ntfy » sur le Play Store |

La SEC (le gendarme boursier américain) ne demande pas de clé, seulement un email de contact.

### 2. Déploiement

Le serveur a besoin de Docker. Docker isole le bot dans un conteneur, et Docker Compose le lance et le relance tout seul.

```bash
scp -r trading-bot <utilisateur>@homelabai:~/     # depuis ton PC, via Tailscale
ssh <utilisateur>@homelabai
cd ~/trading-bot
cp .env.example .env && nano .env && chmod 600 .env
mkdir -p data
docker compose build
```

### 3. Test à blanc

Laisse `DRY_RUN=true`. La préparation du jour peut tourner même quand la bourse est fermée :

```bash
docker compose run --rm bot python -m bot.main --premarket
docker compose run --rm bot python -m bot.main --report
```

### 4. Lancement

```bash
docker compose up -d                # le bot suit son planning tout seul
docker compose logs -f bot          # suivre en direct
```

Après une journée complète en `DRY_RUN=true` sans erreur, passe `DRY_RUN=false` et relance avec `docker compose up -d`.

**Planning (heure de Paris, du lundi au vendredi).**

| Heure | Tâche |
|---|---|
| 14h45 | Préparation du jour |
| 15h45 → 21h15 | Un cycle toutes les 30 min |
| 21h45 | Réduction des positions uniquement |
| 21h50 | Vérification des stops |
| 22h15 | Bilan de la journée |
| 22h30 | Leçons tirées par l'IA |

Les jours fériés américains et les demi-séances sont gérés.

### 5. Suivre les résultats

- **Tableau de bord.** Pour y accéder depuis ton téléphone ou ton PC via Tailscale : `sudo tailscale serve --bg 8088`. Il montre la courbe du bot face au S&P 500 et au « quant seul », les positions, les décisions avec leur raisonnement et les quotas IA.
- **Rapport.** `docker compose run --rm bot python -m bot.main --report`
- **Arrêt d'urgence.** `touch data/KILL` (supprime le fichier pour reprendre). Après un arrêt automatique : `... python -m bot.main --resume`.

## Comment savoir si ça marche

- **Comparer au S&P 500 et au portefeuille « quant seul ».** L'écart avec le « quant seul » mesure la valeur ajoutée de l'IA.
- **Calibration.** La conviction annoncée par l'IA prédit-elle vraiment le résultat en R ?
- **Pouvoir prédictif de chaque signal.** C'est la corrélation de rang avec le rendement à 5 jours.
- **Patience.** Il faut environ 100 trades clôturés, soit plusieurs mois, avant de conclure quoi que ce soit.

## Tests

```bash
pip install -r requirements.txt pytest && python -m pytest tests
```

Les tests couvrent une journée complète avec un faux courtier et une fausse IA, chaque règle de risque, la réparation des réponses IA cassées, le nettoyage des actualités, les stops suiveurs et les métriques.

## Limites connues

- **Quotas Gemini.** Les quotas gratuits sont des estimations (environ 20 requêtes/jour pour 3.8 Flash). Mets les vrais chiffres de aistudio.google.com/rate-limit dans `config.yaml`.
- **Calendrier de la Fed.** Le calendrier 2027 est codé en dur dans `bot/data/events.py` : il faut le mettre à jour chaque année.
- **Données en direct.** Les cotations en direct viennent du flux gratuit IEX (une partie du marché seulement). L'historique vient du flux consolidé, avec 15 minutes de décalage.
