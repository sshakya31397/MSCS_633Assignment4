# 🔧 TROUBLESHOOTING GUIDE

## Common Errors and Solutions

---

## 1. Installation Issues

### Error: "pip: command not found"
```bash
# Solution 1: Use python -m pip
python -m pip install pyod

# Solution 2: Install pip
# Windows
python -m ensurepip --upgrade

# macOS/Linux
sudo apt-get install python3-pip  # Debian/Ubuntu
brew install pip  # macOS with Homebrew
```

### Error: "Permission denied"
```bash
# Solution: Install with --user flag
pip install --user pyod pandas numpy scikit-learn matplotlib seaborn

# Or use virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Error: "pyod installation failed"
```bash
# Solution: Install dependencies first
pip install numpy scipy
pip install scikit-learn
pip install pyod
```

---

## 2. Dataset Issues

### Error: "FileNotFoundError: creditcard.csv"
**Cause:** Dataset not in correct location

**Solutions:**
1. Verify file is in same folder as fraud_detection.py
2. Check exact filename: `creditcard.csv` (lowercase, no spaces)
3. Update path in code if needed:
   ```python
   DATA_PATH = 'path/to/your/creditcard.csv'
   ```

### Error: "UnicodeDecodeError"
**Cause:** File encoding issue

**Solution:**
```python
# In fraud_detection.py, change:
data = pd.read_csv('creditcard.csv', encoding='utf-8')
# Or try:
data = pd.read_csv('creditcard.csv', encoding='latin-1')
```

### Error: "MemoryError" when loading data
**Cause:** Dataset too large for available RAM

**Solution: Use a subset**
```python
# Load only first 100,000 rows
data = pd.read_csv('creditcard.csv', nrows=100000)
```

---

## 3. Runtime Errors

### Error: "ImportError: No module named 'pyod'"
**Cause:** PyOD not installed or wrong Python environment

**Solutions:**
```bash
# Check which Python you're using
which python  # macOS/Linux
where python  # Windows

# Install in correct environment
pip install pyod

# If using virtual environment, activate it first
source venv/bin/activate
```

### Error: "ValueError: Input contains NaN"
**Cause:** Missing values in data

**Solution:**
```python
# In fraud_detection.py, add after loading data:
data = data.dropna()  # Remove rows with missing values
# Or:
data = data.fillna(0)  # Fill missing with 0
```

### Error: "MemoryError" during training
**Cause:** Not enough RAM

**Solutions:**
1. Reduce batch_size:
   ```python
   batch_size=16  # Instead of 32
   ```

2. Use smaller dataset:
   ```python
   data = data.sample(n=100000, random_state=42)
   ```

3. Close other programs

4. Use a computer with more RAM

### Error: "Model training stuck/frozen"
**Cause:** Normal - training takes time

**Expected Duration:**
- Small dataset (10K samples): 30 seconds
- Medium dataset (100K samples): 2-3 minutes
- Full dataset (284K samples): 5-10 minutes

**If truly stuck (>30 min):**
1. Press Ctrl+C to stop
2. Reduce epochs to 30
3. Increase batch_size to 64
4. Try again

---

## 4. Output Issues

### No visualization displayed
**Cause:** Matplotlib backend issue

**Solutions:**
1. Check if PNG file was created:
   ```bash
   ls -l fraud_detection_results.png
   ```

2. Open PNG manually if it exists

3. Add this at start of code:
   ```python
   import matplotlib
   matplotlib.use('Agg')  # Non-interactive backend
   import matplotlib.pyplot as plt
   ```

### Poor quality plots
**Solution: Increase DPI**
```python
plt.savefig('fraud_detection_results.png', dpi=300)  # High quality
```

### Plots look wrong/distorted
**Solution: Check figure size**
```python
fig, axes = plt.subplots(2, 2, figsize=(15, 12))  # Adjust size
```

---

## 5. Performance Issues

### Low Accuracy/Metrics
**Possible Causes & Solutions:**

1. **Not enough training**
   ```python
   epochs=100  # Increase from 50
   ```

2. **Wrong contamination**
   ```python
   contamination=0.0017  # Match actual fraud rate
   ```

3. **Poor architecture**
   ```python
   hidden_neurons=[128, 64, 64, 128]  # Try deeper
   ```

4. **Data not normalized**
   - Verify StandardScaler is being used
   - Check scaled data has mean≈0, std≈1

### Recall Too Low (< 0.70)
**Meaning:** Missing too many fraud cases

**Solutions:**
1. Increase contamination:
   ```python
   contamination=0.002  # More sensitive
   ```

2. More training:
   ```python
   epochs=100
   ```

3. Different architecture:
   ```python
   hidden_neurons=[128, 64, 32, 64, 128]
   ```

### Precision Too Low (< 0.80)
**Meaning:** Too many false alarms

**Solutions:**
1. Decrease contamination:
   ```python
   contamination=0.0005  # More conservative
   ```

2. Increase training:
   ```python
   epochs=100
   ```

---

## 6. Git/GitHub Issues

### Error: "git: command not found"
**Solution:** Install Git
- Windows: https://git-scm.com/download/win
- macOS: `brew install git` or Xcode tools
- Linux: `sudo apt-get install git`

### Error: "Permission denied (publickey)"
**Cause:** SSH key not set up

**Solution: Use HTTPS instead**
```bash
git remote set-url origin https://github.com/username/repo.git
```

### Error: "fatal: not a git repository"
**Solution:**
```bash
git init  # Initialize repository
git add .
git commit -m "Initial commit"
```

### Error: "large files warning"
**Cause:** Trying to push dataset

**Solution:** Ensure .gitignore is working
```bash
# Check .gitignore contains:
*.csv
creditcard.csv

# Remove if already added:
git rm --cached creditcard.csv
```

### Error: "rejected - non-fast-forward"
**Solution:**
```bash
# Pull first, then push
git pull origin main --rebase
git push origin main

# Or force push (careful!)
git push -f origin main
```

---

## 7. Code Execution Issues

### Error: "ModuleNotFoundError: No module named 'sklearn'"
**Solution:**
```bash
pip install scikit-learn
```

### Error: "AttributeError: module has no attribute"
**Cause:** Old version of library

**Solution:**
```bash
pip install --upgrade pyod scikit-learn pandas numpy
```

### Error: "SyntaxError" or "IndentationError"
**Cause:** Code copied incorrectly

**Solution:**
1. Re-download the fraud_detection.py file
2. Use a proper text editor (VS Code, not Word)
3. Check for invisible characters

### Code runs but wrong results
**Checklist:**
- [ ] Dataset is complete (284,807 rows)
- [ ] Features are normalized
- [ ] Train/test split is stratified
- [ ] Random seed is set (42)
- [ ] No data leakage (scaler fit only on train)

---

## 8. Environment Issues

### "Multiple Python versions confusion"
**Solution: Use python3 explicitly**
```bash
python3 --version
python3 -m pip install pyod
python3 fraud_detection.py
```

### "Virtual environment not activating"
**Windows:**
```bash
# Use full path
C:\path\to\project\venv\Scripts\activate.bat

# Or PowerShell
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
source ./venv/bin/activate
```

### "Jupyter kernel not found"
**Solution:**
```bash
pip install ipykernel
python -m ipykernel install --user --name=venv
```

---

## 9. Kaggle Dataset Download Issues

### Can't download - "Login required"
**Solution:**
1. Create free Kaggle account
2. Accept competition rules
3. Download dataset

### Dataset download is ZIP file
**Solution:**
1. Extract ZIP file
2. Find creditcard.csv inside
3. Move to project folder

### "Dataset too large to download"
**Alternative:**
```bash
# Use Kaggle API
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip
```

---

## 10. Assignment Submission Issues

### "GitHub URL not working"
**Checklist:**
- [ ] Repository is public (not private)
- [ ] URL is correct format: https://github.com/username/repo
- [ ] Repository contains all required files
- [ ] README.md is visible

### "Screenshots unclear"
**Solution:**
- Use high resolution (1920x1080 minimum)
- Capture full window
- Save as PNG (not JPG)
- Ensure text is readable

### "Word document formatting issues"
**Tips:**
- Use built-in styles (Heading 1, Heading 2, etc.)
- Insert screenshots as images (not pasted)
- Use page breaks between sections
- Check print preview before submitting

---

## Quick Diagnostic Commands

### Check Python Installation
```bash
python --version
python -m pip --version
```

### Check Installed Packages
```bash
pip list | grep pyod
pip list | grep scikit-learn
pip list | grep pandas
```

### Check File Locations
```bash
# Windows
dir
dir *.csv
dir *.py

# macOS/Linux
ls -la
ls -la *.csv
ls -la *.py
```

### Test Imports
```python
# Run in Python interactive shell
python

>>> import pandas as pd
>>> import numpy as np
>>> from pyod.models.auto_encoder import AutoEncoder
>>> from sklearn.model_selection import train_test_split
>>> print("All imports successful!")
>>> exit()
```

### Check RAM Usage
```python
# In Python
import psutil
ram = psutil.virtual_memory()
print(f"Available RAM: {ram.available / (1024**3):.2f} GB")
print(f"Total RAM: {ram.total / (1024**3):.2f} GB")
```

---

## Still Stuck?

### Debug Steps:
1. Read error message carefully
2. Google the exact error message
3. Check PyOD documentation
4. Review code comments
5. Ask classmates (without sharing code)
6. Contact instructor/TA

### When Asking for Help:
Include:
- Full error message
- Python version (`python --version`)
- Operating system
- What you've already tried
- Relevant code snippet

### Useful Resources:
- **PyOD Issues**: https://github.com/yzhao062/pyod/issues
- **Stack Overflow**: https://stackoverflow.com/
- **Python Docs**: https://docs.python.org/
- **Scikit-learn**: https://scikit-learn.org/stable/

---

## Prevention Tips

### Before Starting:
✅ Test Python installation
✅ Create virtual environment
✅ Install all dependencies
✅ Download dataset
✅ Test with small code snippet

### During Development:
✅ Save frequently
✅ Test incrementally
✅ Commit to Git often
✅ Keep backups
✅ Document changes

### Before Submission:
✅ Run code one final time
✅ Verify all outputs
✅ Check GitHub repository
✅ Review Word document
✅ Test all links

---

## Emergency Contacts

### If Due Today:
1. Run code with smaller dataset (faster)
2. Use screenshots from this run
3. Submit what you have
4. Explain issues in document

### If Total Failure:
1. Document what you tried
2. Include error messages
3. Show your effort
4. Request extension with evidence

---

**Remember:** Most issues have simple solutions. Read error messages carefully, search online, and don't give up!

**Last Updated:** November 2, 2025

