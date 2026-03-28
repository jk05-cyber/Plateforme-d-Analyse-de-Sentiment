# Compilation du rapport LaTeX

Le fichier principal est :

- `rapport_lstm_sentiment.tex`

## 1. Installer LaTeX sous Windows

Option recommandee :

- installer **MiKTeX**

Pendant l'installation :

- activer l'installation automatique des packages manquants

## 2. Verifier l'installation

Dans PowerShell :

```powershell
pdflatex -v
latexmk -v
```

Si `pdflatex` fonctionne mais pas `latexmk`, le projet peut quand meme etre compile avec la recette `pdflatex x2` fournie dans `.vscode/settings.json`.

## 3. Compiler dans VS Code

1. Ouvrir le dossier du projet dans VS Code
2. Ouvrir `rapport_lstm_sentiment.tex`
3. Lancer `LaTeX Workshop: Build LaTeX project`
4. Choisir si besoin la recette `pdflatex x2`

## 4. Fichiers generes

La compilation produira normalement :

- `rapport_lstm_sentiment.pdf`
- `rapport_lstm_sentiment.aux`
- `rapport_lstm_sentiment.log`
- `rapport_lstm_sentiment.synctex.gz`

## 5. En cas d'erreur

Si VS Code affiche `spawn latexmk ENOENT`, cela signifie que `latexmk` n'est pas installe ou pas present dans le `PATH`.

Dans ce cas :

- installer MiKTeX ou TeX Live
- redemarrer VS Code
- reessayer avec la recette `pdflatex x2`
