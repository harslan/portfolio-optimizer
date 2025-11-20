# Deployment Guide: Streamlit Cloud

This guide will help you deploy your Portfolio Optimizer app to Streamlit Cloud.

## Prerequisites

1. **GitHub Account**: You need a GitHub account (free)
2. **Streamlit Cloud Account**: Sign up at https://streamlit.io/cloud (free)
3. **Git Repository**: Your code needs to be in a GitHub repository

## Step-by-Step Deployment

### Step 1: Initialize Git Repository (if not done)

```bash
git init
git add .
git commit -m "Initial commit: Portfolio Optimizer app"
```

### Step 2: Create GitHub Repository

1. Go to https://github.com/new
2. Create a new repository (e.g., `portfolio-optimizer`)
3. **Do NOT** initialize with README, .gitignore, or license (we already have these)
4. Copy the repository URL

### Step 3: Push to GitHub

```bash
git remote add origin https://github.com/YOUR_USERNAME/portfolio-optimizer.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username and `portfolio-optimizer` with your repository name.

### Step 4: Deploy to Streamlit Cloud

1. Go to https://share.streamlit.io/
2. Click **"New app"**
3. Sign in with your GitHub account
4. Select your repository: `YOUR_USERNAME/portfolio-optimizer`
5. Set **Main file path**: `app.py`
6. Click **"Deploy!"**

### Step 5: Wait for Deployment

- Streamlit Cloud will automatically install dependencies from `requirements.txt`
- The app will be available at: `https://YOUR_USERNAME-portfolio-optimizer.streamlit.app`
- Deployment usually takes 1-2 minutes

## Important Notes

### Requirements.txt
- The `requirements.txt` file is configured for cloud deployment
- `gurobipy` is commented out (requires license, not available on free tier)
- The app uses `scipy` for optimization (works perfectly on cloud)

### App Configuration
- The app automatically uses `optimizer_scipy.py` (no Gurobi needed)
- All features work on the free tier
- No API keys or secrets required

### Updating Your App

After making changes:
```bash
git add .
git commit -m "Your commit message"
git push
```

Streamlit Cloud will automatically redeploy your app!

## Troubleshooting

### App won't deploy
- Check that `app.py` is in the root directory
- Verify `requirements.txt` has all dependencies
- Check the deployment logs in Streamlit Cloud dashboard

### Import errors
- Make sure all Python files are in the repository
- Check that file names match imports (case-sensitive)

### Performance issues
- Streamlit Cloud free tier has resource limits
- For heavy computations, consider caching with `@st.cache_data`

## Your App URL

Once deployed, your app will be available at:
**https://YOUR_USERNAME-portfolio-optimizer.streamlit.app**

Enjoy your live portfolio optimizer! 🚀

