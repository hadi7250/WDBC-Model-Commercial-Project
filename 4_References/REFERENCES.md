# Références du projet : jeu de données et ressources utilisées

Diagnostic du cancer du sein sur le jeu WDBC. Siwar Raouafi, décembre 2026.

Chaque entrée indique entre crochets **à quoi elle sert** dans le projet. Les mêmes références existent au format BibTeX dans `references.bib`.

## 1. Jeu de données (dataset)

Un seul jeu de données est utilisé : **Breast Cancer Wisconsin (Diagnostic)**, WDBC.

| Élément | Détail |
|---|---|
| Contenu | 569 cas (357 bénins, 212 malins), 30 variables numériques, un identifiant et le diagnostic confirmé |
| Source officielle | UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic |
| Licence | CC BY 4.0 (réutilisation libre en citant les auteurs) |
| Fichiers fournis | `2_Code/data/wdbc.data` (données brutes, non modifiées) et `2_Code/data/wdbc.names` (description officielle) |
| SHA-256 de `wdbc.data` | `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a` |

Si le fichier `wdbc.data` est absent, le notebook le télécharge depuis l'UCI.

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B (Jeu de données déposé à l'UCI en novembre 1995, licence CC BY 4.0.) **[Seul jeu de données du projet (569 cas, 30 variables)]**
- Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proc. SPIE 1905, Biomedical Image Processing and Biomedical Visualization*, 861–870. https://doi.org/10.1117/12.148698 **[Construction des 30 variables ; 97,5 % annoncés dans wdbc.names]**
- Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1994). Machine learning techniques to diagnose breast cancer from image-processed nuclear features of fine needle aspirates. *Cancer Letters*, *77*(2–3), 163–171. https://doi.org/10.1016/0304-3835(94)90099-X **[Description des images et du diagnostic]**

## 2. Article de référence

Copies fournies (accès libre, CC BY 4.0) : l'article, `2_Code/docs/Rahman2021_peerj-cs-344.pdf`, dont le § 5.7 du notebook extrait les Tables 2, 3 et 7 pour vérifier les valeurs saisies à la main ; et le code MATLAB des auteurs, `2_Code/docs/Rahman2021_code_S1.docx` (fichier supplémentaire, https://doi.org/10.7717/peerj-cs.344/supp-1).

- Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., & Usman, O. L. (2021). Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer. *PeerJ Computer Science*, *7*, e344. https://doi.org/10.7717/peerj-cs.344 (Accès libre, licence CC BY 4.0.) **[Article étudié et reproduit]**

## 3. Travaux connexes sur WDBC

Travaux cités par l'article ou comparés dans l'état de l'art (rapport § 2, notebook § 1.3 et 5.8).

- Örkcü, H. H., & Bal, H. (2011). Comparing performances of backpropagation and genetic algorithms in the data classification. *Expert Systems with Applications*, *38*(4), 3703–3709. https://doi.org/10.1016/j.eswa.2010.09.028 **[AG et rétropropagation]**
- Salama, G., & Abdelhalim, M. Z. M. (2012). Breast cancer diagnosis on three different datasets using multi-classifiers. *International Journal of Computer and Information Technology*, *1*(1), 36–43. **[SMO, 97,70 %]**
- Malmir, H., Farokhi, F., & Sabbaghi-Nadooshan, R. (2013). Optimization of data mining with evolutionary algorithms for cloud computing application. *ICCKE 2013*, 343–347. IEEE. https://doi.org/10.1109/ICCKE.2013.6682821 **[ICA-MLP et PSO]**
- Koyuncu, H., & Ceylan, R. (2013). Artificial neural network based on rotation forest for biomedical pattern classification. *36th International Conference on Telecommunications and Signal Processing (TSP)*, 581–585. IEEE. https://doi.org/10.1109/TSP.2013.6614001 **[Rotation Forest + ANN]**
- Zheng, B., Yoon, S. W., & Lam, S. S. (2014). Breast cancer diagnosis based on feature extraction using a hybrid of K-means and support vector machine algorithms. *Expert Systems with Applications*, *41*(4), 1476–1482. https://doi.org/10.1016/j.eswa.2013.08.044 **[K-means + SVM]**
- Xue, B., Zhang, M., & Browne, W. N. (2014). Particle swarm optimisation for feature selection in classification: Novel initialisation and updating mechanisms. *Applied Soft Computing*, *18*, 261–276. https://doi.org/10.1016/j.asoc.2013.09.018 **[PSO, 92,98 %]**
- Nekkaa, M., & Boughaci, D. (2015). A memetic algorithm with support vector machine for feature selection and classification. *Memetic Computing*, *7*(1), 59–73. https://doi.org/10.1007/s12293-015-0153-2 **[Algorithme mémétique + SVM]**
- Aalaei, S., Shahraki, H., Rowhanimanesh, A., & Eslami, S. (2016). Feature selection using genetic algorithm for breast cancer diagnosis: experiment on three different datasets. *Iranian Journal of Basic Medical Sciences*, *19*(5), 476–482. https://pmc.ncbi.nlm.nih.gov/articles/PMC4923467/ **[AG + ANN, 96,50 %]**
- Chaurasia, V., & Pal, S. (2017). A novel approach for breast cancer detection using data mining techniques. *International Journal of Innovative Research in Computer and Communication Engineering*, *2*(1), 17. **[RBFNN, 97,0 %]**
- Amrane, M., Oukid, S., Gagaoua, I., & Ensari, T. (2018). Breast cancer classification using machine learning. *2018 Electric Electronics, Computer Science, Biomedical Engineerings' Meeting (EBBT)*, 1–4. IEEE. https://doi.org/10.1109/EBBT.2018.8391453 **[KNN, 97,51 %]**
- Idri, A., El Ouassif, B., Hosni, M., & Abnane, I. (2020). Assessing the impact of parameters tuning in ensemble based breast cancer classification. *Health and Technology*, *10*(5), 1239–1255. https://doi.org/10.1007/s12553-020-00453-2 (Citée « Ali, Hosni & Abnane (2020) » dans l'article de référence.) **[GSVM / ensembles]**
- Abdar, M., Zomorodi-Moghadam, M., Zhou, X., Gururajan, R., Tao, X., Barua, P. D., & Gururajan, R. (2020). A new nested ensemble technique for automated diagnosis of breast cancer. *Pattern Recognition Letters*, *132*, 123–131. https://doi.org/10.1016/j.patrec.2018.11.004 **[Ensemble imbriqué, 98,07 %]**
- Jijitha, S., & Amudha, T. (2020). Breast cancer prognosis using machine learning techniques and genetic algorithm: experiment on six different datasets. In *Evolutionary Computing and Mobile Sustainable Networks*, 703–711. Springer. https://doi.org/10.1007/978-981-15-5258-8_65 **[LR et KNN + AG]**
- Thiyagarajan, S., Chakravarthy, T., & Arivoli, P. V. (2020). Diagnosing breast cancer with machine learning algorithms. *International Journal of Life Science and Pharma Research*, SP-07, 42. **[ANN, 96,2 %]**
- Quy, H. D., Van Kien, C., Anh, H. P. H., & Son, N. N. (2020). Machine learning-based evolutionary neural network approach applied in breast cancer tumor classification. In *International Conference on Green Technology and Sustainable Development (GTSD 2020)*, 72–83. Springer. https://doi.org/10.1007/978-3-030-62324-1_7 **[APSO-NN, 98,24 %]**

## 4. Méthode de Taguchi et réseaux de neurones

- Phadke, M. S. (1989). *Quality Engineering Using Robust Design*. Prentice Hall. **[Rapport S/N et plans orthogonaux]**
- Wu, Y., & Wu, A. (2000). *Taguchi Methods for Robust Design*. ASME Press. https://doi.org/10.1115/1.801578 **[Rapport S/N et plans orthogonaux]**
- Taguchi, G., Chowdhury, S., & Wu, Y. (2005). *Taguchi's Quality Engineering Handbook*. Wiley. https://doi.org/10.1002/9780470258354 **[Tableaux orthogonaux, essai de confirmation]**
- Plackett, R. L., & Burman, J. P. (1946). The design of optimum multifactorial experiments. *Biometrika*, *33*(4), 305–325. https://doi.org/10.1093/biomet/33.4.305 **[Contrôle d'orthogonalité de la Table 1]**
- Khaw, J. F. C., Lim, B. S., & Lim, L. E. N. (1995). Optimal design of neural networks using the Taguchi method. *Neurocomputing*, *7*(3), 225–245. https://doi.org/10.1016/0925-2312(94)00013-I **[Taguchi appliqué aux réseaux]**
- Peterson, G. E., St. Clair, D. C., Aylward, S. R., & Bond, W. E. (1995). Using Taguchi's method of experimental design to control errors in layered perceptrons. *IEEE Transactions on Neural Networks*, *6*(4), 949–961. https://doi.org/10.1109/72.392257 **[Taguchi appliqué aux réseaux]**
- Yang, S. M., & Lee, G. S. (1999). Neural network design by using Taguchi method. *Journal of Dynamic Systems, Measurement, and Control*, *121*(3), 560–563. https://doi.org/10.1115/1.2802515 **[Taguchi appliqué aux réseaux]**
- Packianather, M. S., Drake, P. R., & Rowlands, H. (2000). Optimizing the parameters of multilayered feedforward neural networks through Taguchi design of experiments. *Quality and Reliability Engineering International*, *16*(6), 461–473. https://doi.org/10.1002/1099-1638(200011/12)16:6%3C461::AID-QRE341%3E3.0.CO;2-G **[Taguchi appliqué aux réseaux]**
- Kim, Y.-S., & Yum, B.-J. (2004). Robust design of multilayer feedforward neural networks: an experimental approach. *Engineering Applications of Artificial Intelligence*, *17*(3), 249–263. https://doi.org/10.1016/j.engappai.2003.12.005 **[Taguchi appliqué aux réseaux]**
- Tortum, A., Yayla, N., Çelik, C., & Gökdağ, M. (2007). The investigation of model selection criteria in artificial neural networks by the Taguchi method. *Physica A: Statistical Mechanics and its Applications*, *386*(1), 446–468. https://doi.org/10.1016/j.physa.2007.07.064 **[Taguchi appliqué aux réseaux]**

## 5. Processus, modèles et prétraitement

- Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc. **[Méthodologie de travail]**
- Yeo, I.-K., & Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry. *Biometrika*, *87*(4), 954–959. https://doi.org/10.1093/biomet/87.4.954 **[Prétraitement]**
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980 **[Apprentissage de l'IANN]**
- Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, *45*(1–3), 503–528. https://doi.org/10.1007/BF01589116 **[Apprentissage du T-MLP]**
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, 61–74. MIT Press. **[Calibration du SVM]**
- Chow, C. K. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory*, *16*(1), 41–46. https://doi.org/10.1109/TIT.1970.1054406 **[Option de rejet]**
- Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*, *3*(1), 32–35. https://doi.org/10.1002/1097-0142(1950)3:1%3C32::AID-CNCR2820030106%3E3.0.CO;2-3 **[Choix du seuil]**

## 6. Évaluation et tests statistiques

- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, *7*, 91. https://doi.org/10.1186/1471-2105-7-91 **[Évaluation imbriquée]**
- Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, *11*, 2079–2107. https://jmlr.org/papers/v11/cawley10a.html **[Évaluation imbriquée]**
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, *52*(3), 239–281. https://doi.org/10.1023/A:1024068626366 **[t-test corrigé, IC95]**
- Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004), LNCS 3056*, 3–12. Springer. https://doi.org/10.1007/978-3-540-24775-3_3 **[CV répétée 10 × 10]**
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, *10*(7), 1895–1923. https://doi.org/10.1162/089976698300017197 **[Test de McNemar]**
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, *7*, 1–30. https://jmlr.org/papers/v7/demsar06a.html **[Comparaisons multiples]**
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, *6*(2), 65–70. https://www.jstor.org/stable/4615733 **[Correction de Holm]**
- Chicco, D., & Jurman, G. (2020). The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation. *BMC Genomics*, *21*, 6. https://doi.org/10.1186/s12864-019-6413-7 **[Métrique MCC]**
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, *1*(6), 80–83. https://doi.org/10.2307/3001968 **[Test apparié secondaire]**
- Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *The Annals of Mathematical Statistics*, *18*(1), 50–60. https://doi.org/10.1214/aoms/1177730491 **[Conflit d'indices, cas rejetés ou acceptés]**
- Kendall, M. G., & Babington Smith, B. (1939). The problem of m rankings. *The Annals of Mathematical Statistics*, *10*(3), 275–287. https://doi.org/10.1214/aoms/1177732186 **[Stabilité des explications (W)]**

## 7. Explicabilité (XAI)

- Shapley, L. S. (1953). A value for n-person games. In *H. W. Kuhn & A. W. Tucker (Eds.), Contributions to the Theory of Games II*, 307–317. Princeton University Press. https://doi.org/10.1515/9781400881970-018 **[Valeurs de Shapley]**
- Castro, J., Gómez, D., & Tejada, J. (2009). Polynomial calculation of the Shapley value based on sampling. *Computers & Operations Research*, *36*(5), 1726–1730. https://doi.org/10.1016/j.cor.2008.04.004 **[Calcul par permutations]**
- Štrumbelj, E., & Kononenko, I. (2014). Explaining prediction models and individual predictions with feature contributions. *Knowledge and Information Systems*, *41*(3), 647–665. https://doi.org/10.1007/s10115-013-0679-x **[Masquage par cas de référence]**
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774. https://arxiv.org/abs/1705.07874 **[SHAP]**
- Jullum, M., Redelmeier, A., & Aas, K. (2021). *groupShapley: Efficient prediction explanation with Shapley values for feature groups*. arXiv:2106.12228. https://arxiv.org/abs/2106.12228 **[Shapley par groupes de variables]**
- Aas, K., Jullum, M., & Løland, A. (2021). Explaining individual predictions when features are dependent: More accurate approximations to Shapley values. *Artificial Intelligence*, *298*, 103502. https://doi.org/10.1016/j.artint.2021.103502 **[Variables corrélées, perspective]**
- Strobl, C., Boulesteix, A.-L., Kneib, T., Augustin, T., & Zeileis, A. (2008). Conditional variable importance for random forests. *BMC Bioinformatics*, *9*, 307. https://doi.org/10.1186/1471-2105-9-307 **[Importance et corrélations]**
- Hooker, G., Mentch, L., & Zhou, S. (2021). Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance. *Statistics and Computing*, *31*, 82. https://doi.org/10.1007/s11222-021-10057-z **[Limites de la permutation]**
- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. *Advances in Neural Information Processing Systems*, *31*. https://arxiv.org/abs/1810.03292 **[Contrôle par étiquettes mélangées]**
- Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the visualization of what a deep neural network has learned. *IEEE Transactions on Neural Networks and Learning Systems*, *28*(11), 2660–2673. https://doi.org/10.1109/TNNLS.2016.2599820 **[Test de suppression]**
- Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models. *British Machine Vision Conference (BMVC)*. https://arxiv.org/abs/1806.07421 **[Test de suppression]**
- Craven, M. W., & Shavlik, J. W. (1996). Extracting tree-structured representations of trained networks. *Advances in Neural Information Processing Systems*, *8*, 24–30. https://papers.nips.cc/paper/1995/hash/45f31d16b1058d586fc3be7207b58053-Abstract.html **[Arbre de substitution]**
- Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. *Harvard Journal of Law & Technology*, *31*(2), 841–887. https://arxiv.org/abs/1711.00399 **[Contrefactuels]**
- Doshi-Velez, F., & Kim, B. (2017). *Towards a rigorous science of interpretable machine learning*. arXiv:1702.08608. https://arxiv.org/abs/1702.08608 **[Évaluation des explications]**
- Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*, *1*(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x **[Modèles lisibles]**

## 8. Contexte médical

- Bray, F., Laversanne, M., Sung, H., Ferlay, J., Siegel, R. L., Soerjomataram, I., & Jemal, A. (2024). Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. *CA: A Cancer Journal for Clinicians*, *74*(3), 229–263. https://doi.org/10.3322/caac.21834 **[Nombre de cas et de décès]**
- Organisation mondiale de la santé (2024). *Cancer du sein : aide-mémoire*. OMS. https://www.who.int/news-room/fact-sheets/detail/breast-cancer **[Nombre de cas et de décès]**

## 9. Documentation technique et logiciels

Versions installées par `2_Code/requirements.txt` et utilisées pour produire les résultats.

- Python Software Foundation (2026). *Python 3.12 documentation* (version 3.12.16). https://docs.python.org/3.12/ **[Langage ; version 3.12.16]**
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830. https://scikit-learn.org/stable/ **[Modèles, prétraitement, validation croisée ; version 1.9.1]**
- Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*, *18*(17), 1–5. https://imbalanced-learn.org/stable/ **[RUSBoost ; version 0.14.2]**
- Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92–96. https://doi.org/10.25080/Majora-92bf1922-011 **[ANOVA ; version 0.15.0]**
- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, *585*, 357–362. https://doi.org/10.1038/s41586-020-2649-2 **[Calcul, moteur de Shapley ; version 2.5.5]**
- Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, *17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2 **[Tests statistiques ; version 1.18.1]**
- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. https://doi.org/10.25080/Majora-92bf1922-00a **[Tableaux de données ; version 3.1.1]**
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, *9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55 **[Figures ; version 3.11.2]**
- Waskom, M. L. (2021). seaborn: statistical data visualization. *Journal of Open Source Software*, *6*(60), 3021. https://doi.org/10.21105/joss.03021 **[Figures ; version 0.13.2]**
- Joblib developers (2026). *Joblib: running Python functions as pipeline jobs* (version 1.6.0). https://joblib.readthedocs.io/en/stable/ **[Calcul parallèle, sauvegarde du modèle ; version 1.6.0]**
- SHAP contributors (2026). *SHAP documentation* (version 0.54.1). https://shap.readthedocs.io/en/latest/ **[Analyse SHAP par variable (§ 5.6.1) ; version 0.54.1]**
- pypdf contributors (2026). *pypdf documentation* (version 7.2.0). https://pypdf.readthedocs.io/en/stable/ **[Lecture des tableaux de l'article (§ 5.7) ; version 7.2.0]**
- Snowflake Inc. (2026). *Streamlit documentation* (version 1.68.0). https://docs.streamlit.io/ **[Application de démonstration ; version 1.68.0]**
- Kluyver, T., et al. (2016). Jupyter Notebooks – a publishing format for reproducible computational workflows. In *Positioning and Power in Academic Publishing*. IOS Press. https://doi.org/10.3233/978-1-61499-649-1-87 **[Notebook ; version 7.6.5]**

## 10. Usage, marché et réglementation (partie marketing)

Sources des chiffres et des règles cités dans la partie marketing de la présentation.

- Yu, Y.-H., Wei, W., & Liu, J.-L. (2012). Diagnostic value of fine-needle aspiration biopsy for breast mass: a systematic review and meta-analysis. *BMC Cancer*, *12*, 41. https://doi.org/10.1186/1471-2407-12-41 **[Performance de la cytoponction lue par des spécialistes]**
- Metter, D. M., Colgan, T. J., Leung, S. T., Timmons, C. F., & Park, J. Y. (2019). Trends in the US and Canadian pathologist workforces from 2007 to 2017. *JAMA Network Open*, *2*(5), e194337. https://doi.org/10.1001/jamanetworkopen.2019.4337 **[Baisse du nombre de pathologistes]**
- Field, A. S., Raymond, W. A., & Schmitt, F. C. (2019). The International Academy of Cytology Yokohama System for reporting breast fine needle aspiration biopsy cytopathology. *Acta Cytologica*, *63*(4), 255–256. https://doi.org/10.1159/000501055 **[Cinq catégories de compte rendu ; recul de la cytoponction face à la microbiopsie]**
- U.S. Food and Drug Administration (2021). *De Novo DEN200080: Paige Prostate, software algorithm device to assist users in digital pathology*. FDA. https://www.accessdata.fda.gov/cdrh_docs/pdf20/DEN200080.pdf **[Précédent : une IA de seconde lecture autorisée en pathologie]**
- Union européenne (2024). *Règlement (UE) 2024/1689 établissant des règles harmonisées concernant l'intelligence artificielle*. Journal officiel de l'Union européenne. https://eur-lex.europa.eu/eli/reg/2024/1689/oj (Version consolidée du 27 juillet 2026 consultée : art. 6 et 113, annexe I.) **[IA à haut risque]**
- Union européenne (2017). *Règlements (UE) 2017/745 (dispositifs médicaux) et 2017/746 (dispositifs de diagnostic in vitro)*. Journal officiel de l'Union européenne. https://eur-lex.europa.eu/eli/reg/2017/745/oj **[Statut du logiciel de diagnostic]**

## 11. Code écrit pour le projet

- Le notebook, l'application de démonstration et `2_Code/src/explication.py` ont été écrits pour ce projet. Le moteur de valeurs de Shapley par groupes est validé contre le calcul exact (notebook § 5.6.2).
- L'IANN a été réécrit en Python d'après l'article et le script MATLAB publié en fichier supplémentaire (S1). Ce script n'entraîne qu'un réseau : il ne contient ni Taguchi, ni test sur 170 cas, ni validation croisée, ni graine.
