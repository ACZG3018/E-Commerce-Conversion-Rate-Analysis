### **Requirements & Installation**
You will need Python 3.7+ to run this project. The required external libraries are:

- numpy (Numerical operations)
- pandas (Data manipulation and CSV loading)
- matplotlib (Plotting and interactive UI buttons)
- seaborn (Plot styling)
- scipy (L-BFGS-B optimization engine)
- scikit-learn (Data scaling and ROC/AUC metrics)
- You can install all dependencies using pip:

```python
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

### **Project Idea**
This project demonstrates the application of Maximum Likelihood Estimation (MLE) to predict online shopper conversion based on their browsing time. By utilizing the UCI Online Shoppers Purchasing Intention dataset, the script models the probability of a user completing a purchase (Revenue) based on the time they spend interacting with product-related pages (ProductRelated_Duration).

The core engine is a custom logistic regression implementation built from scratch. It uses scipy.optimize.minimize to find the optimal parameters that minimize the negative log-likelihood (NLL) with L2 regularization.

Beyond statistical modeling, the project emphasizes business context by calculating expected revenue based on an assumed average cart value. Finally, it allows us to visualize the data interactively using matplotlib to explore model convergence, prediction curves, expected revenue, and overall model performance (ROC AUC).