# vnstudio-mini

Version web légère de VNStudio pour les TD de Vision par ordinateur (série 1). Il tourne dans le navigateur via OpenCV.js (WASM).

## Dev

```bash
npm install
npm run dev
```

## Build / déploiement GitHub Pages

Le workflow `.github/workflows/deploy.yml` build et déploie automatiquement sur push vers `main`, à condition d'activer GitHub Pages → Source: GitHub Actions dans les paramètres du repo.

Si le repo n'est pas nommé `vnstudio-mini`, adapte `base` dans [vite.config.ts](vite.config.ts) (ou passe `VITE_BASE=/mon-repo/` au build).

## Ajouter un node

1. Créer `src/nodes/monNode.ts` exportant un `NodeDef` (voir `src/nodes/grayscale.ts` pour un exemple minimal).
2. L'enregistrer dans `src/engine/registry.ts`.
3. Les ports colorés suivent la convention VNStudio : image=bleu, mask=gris, scalar=jaune, regions=vert, dict=violet, points=rose, string=orange (`src/ui/portColors.ts`).
