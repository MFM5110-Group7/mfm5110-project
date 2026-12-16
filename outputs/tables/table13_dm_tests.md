| index   | market     | loss   |   H | model_1       | model_2           |   mean_loss_diff |   DM_stat |     DM_p |   p_lag10 |   p_lag20 | family     |   Holm_p |
|:--------|:-----------|:-------|----:|:--------------|:------------------|-----------------:|----------:|---------:|----------:|----------:|:-----------|---------:|
| 000300  | return     | abs    | 486 | ARMA          | Constant mean     |         0.012184 |  2.06508  | 0.038916 |  0.062848 |  0.090848 | original   | 1        |
| 000300  | return     | abs    | 486 | ARMA          | Zero (RW)         |         0.012422 |  2.10713  | 0.035106 |  0.057479 |  0.084739 | original   | 1        |
| 000300  | return     | abs    | 486 | Constant mean | Zero (RW)         |         0.000238 |  1.48134  | 0.138516 |  0.12755  |  0.137086 | original   | 1        |
| 000300  | return     | sq     | 486 | ARMA          | Constant mean     |         0.014082 |  0.813871 | 0.415719 |  0.425896 |  0.418463 | original   | 1        |
| 000300  | return     | sq     | 486 | ARMA          | Zero (RW)         |         0.014625 |  0.848361 | 0.396237 |  0.405342 |  0.398634 | original   | 1        |
| 000300  | return     | sq     | 486 | Constant mean | Zero (RW)         |         0.000543 |  1.48449  | 0.137679 |  0.146931 |  0.131384 | original   | 1        |
| 000300  | volatility | abs    | 486 | GARCH         | EGARCH            |        -0.011961 | -1.37767  | 0.168306 |  0.246218 |  0.319007 | volatility | 1        |
| 000300  | volatility | abs    | 486 | GARCH         | GJR-GARCH         |         0.000687 |  0.234561 | 0.814549 |  0.840765 |  0.861363 | volatility | 1        |
| 000300  | volatility | abs    | 486 | GARCH         | Historical std    |        -0.256965 | -7.88143  | 0        |  0        |  0        | volatility | 0        |
| 000300  | volatility | abs    | 486 | EGARCH        | GJR-GARCH         |         0.012648 |  1.88239  | 0.059783 |  0.117324 |  0.188264 | volatility | 1        |
| 000300  | volatility | abs    | 486 | EGARCH        | Historical std    |        -0.245004 | -9.37512  | 0        |  0        |  0        | volatility | 0        |
| 000300  | volatility | abs    | 486 | GJR-GARCH     | Historical std    |        -0.257652 | -8.29331  | 0        |  0        |  0        | volatility | 0        |
| 000300  | volatility | sq     | 486 | GARCH         | EGARCH            |        -0.009512 | -0.25707  | 0.797125 |  0.811294 |  0.799064 | volatility | 1        |
| 000300  | volatility | sq     | 486 | GARCH         | GJR-GARCH         |        -0.001964 | -0.144567 | 0.885053 |  0.889916 |  0.882259 | volatility | 1        |
| 000300  | volatility | sq     | 486 | GARCH         | Historical std    |        -0.385865 | -4.15171  | 3.3e-05  |  0.000109 |  0.000128 | volatility | 0.001056 |
| 000300  | volatility | sq     | 486 | EGARCH        | GJR-GARCH         |         0.007548 |  0.306545 | 0.759189 |  0.782519 |  0.778645 | volatility | 1        |
| 000300  | volatility | sq     | 486 | EGARCH        | Historical std    |        -0.376353 | -6.22543  | 0        |  0        |  0        | volatility | 0        |
| 000300  | volatility | sq     | 486 | GJR-GARCH     | Historical std    |        -0.383901 | -4.68298  | 3e-06    |  1.5e-05  |  3.1e-05  | volatility | 9.9e-05  |
| 000300  | variance   | abs    | 486 | GARCH         | EGARCH            |         0.014208 |  0.368526 | 0.712481 |  0.753837 |  0.786018 | original   | 1        |
| 000300  | variance   | abs    | 486 | GARCH         | GJR-GARCH         |         0.0095   |  0.862089 | 0.388638 |  0.438372 |  0.47305  | original   | 1        |
| 000300  | variance   | abs    | 486 | GARCH         | Constant variance |        -0.537234 | -4.81275  | 1e-06    |  0.000108 |  0.001439 | original   | 0.000101 |
| 000300  | variance   | abs    | 486 | EGARCH        | GJR-GARCH         |        -0.004709 | -0.157988 | 0.874466 |  0.895127 |  0.911309 | original   | 1        |
| 000300  | variance   | abs    | 486 | EGARCH        | Constant variance |        -0.551443 | -6.99647  | 0        |  0        |  5e-06    | original   | 0        |
| 000300  | variance   | abs    | 486 | GJR-GARCH     | Constant variance |        -0.546734 | -5.25744  | 0        |  2.6e-05  |  0.000579 | original   | 1e-05    |
| 000300  | variance   | sq     | 486 | GARCH         | EGARCH            |        -0.624093 | -0.496872 | 0.619279 |  0.609945 |  0.551666 | original   | 1        |
| 000300  | variance   | sq     | 486 | GARCH         | GJR-GARCH         |        -0.40532  | -0.732718 | 0.46373  |  0.464184 |  0.428784 | original   | 1        |
| 000300  | variance   | sq     | 486 | GARCH         | Constant variance |        -2.75294  | -1.06286  | 0.287845 |  0.264904 |  0.190391 | original   | 1        |
| 000300  | variance   | sq     | 486 | EGARCH        | GJR-GARCH         |         0.218773 |  0.305767 | 0.759782 |  0.750951 |  0.698899 | original   | 1        |
| 000300  | variance   | sq     | 486 | EGARCH        | Constant variance |        -2.12885  | -1.5578   | 0.119281 |  0.09281  |  0.04684  | original   | 1        |
| 000300  | variance   | sq     | 486 | GJR-GARCH     | Constant variance |        -2.34762  | -1.14475  | 0.252314 |  0.223502 |  0.143815 | original   | 1        |
| 000300  | variance   | QLIKE  | 486 | GARCH         | EGARCH            |        -0.045324 | -1.30307  | 0.19255  |  0.200543 |  0.185166 | QLIKE      | 1        |
| 000300  | variance   | QLIKE  | 486 | GARCH         | GJR-GARCH         |        -0.007532 | -0.589284 | 0.555671 |  0.546443 |  0.542307 | QLIKE      | 1        |
| 000300  | variance   | QLIKE  | 486 | GARCH         | Constant variance |        -0.361572 | -3.515    | 0.00044  |  8.1e-05  |  1.1e-05  | QLIKE      | 0.007476 |
| 000300  | variance   | QLIKE  | 486 | EGARCH        | GJR-GARCH         |         0.037793 |  1.67113  | 0.094696 |  0.10739  |  0.092393 | QLIKE      | 1        |
| 000300  | variance   | QLIKE  | 486 | EGARCH        | Constant variance |        -0.316247 | -3.99154  | 6.6e-05  |  2e-06    |  0        | QLIKE      | 0.001379 |
| 000300  | variance   | QLIKE  | 486 | GJR-GARCH     | Constant variance |        -0.35404  | -3.80218  | 0.000143 |  1.6e-05  |  1e-06    | QLIKE      | 0.002725 |
| 399006  | return     | abs    | 486 | ARMA          | Constant mean     |         0.010134 |  1.08725  | 0.276925 |  0.285209 |  0.292672 | original   | 1        |
| 399006  | return     | abs    | 486 | ARMA          | Zero (RW)         |         0.012366 |  1.31596  | 0.188187 |  0.196596 |  0.201203 | original   | 1        |
| 399006  | return     | abs    | 486 | Constant mean | Zero (RW)         |         0.002232 |  3.04045  | 0.002362 |  0.003407 |  0.00119  | original   | 0.148824 |
| 399006  | return     | sq     | 486 | ARMA          | Constant mean     |         0.035511 |  0.589679 | 0.555406 |  0.537022 |  0.462626 | original   | 1        |
| 399006  | return     | sq     | 486 | ARMA          | Zero (RW)         |         0.038158 |  0.623312 | 0.53308  |  0.513009 |  0.435725 | original   | 1        |
| 399006  | return     | sq     | 486 | Constant mean | Zero (RW)         |         0.002647 |  1.12202  | 0.261855 |  0.207185 |  0.169979 | original   | 1        |
| 399006  | volatility | abs    | 486 | GARCH         | EGARCH            |         0.02308  |  1.16979  | 0.242085 |  0.327137 |  0.398476 | volatility | 1        |
| 399006  | volatility | abs    | 486 | GARCH         | GJR-GARCH         |         0.008196 |  2.41588  | 0.015697 |  0.048602 |  0.102362 | volatility | 0.408134 |
| 399006  | volatility | abs    | 486 | GARCH         | Historical std    |        -0.262666 | -4.38542  | 1.2e-05  |  0.000384 |  0.003401 | volatility | 0.000382 |
| 399006  | volatility | abs    | 486 | EGARCH        | GJR-GARCH         |        -0.014885 | -0.871351 | 0.383562 |  0.462775 |  0.523631 | volatility | 1        |
| 399006  | volatility | abs    | 486 | EGARCH        | Historical std    |        -0.285747 | -6.49144  | 0        |  0        |  1.6e-05  | volatility | 0        |
| 399006  | volatility | abs    | 486 | GJR-GARCH     | Historical std    |        -0.270862 | -4.72186  | 2e-06    |  0.000129 |  0.001551 | volatility | 8.4e-05  |
| 399006  | volatility | sq     | 486 | GARCH         | EGARCH            |         0.070344 |  0.393098 | 0.694247 |  0.704404 |  0.671276 | volatility | 1        |
| 399006  | volatility | sq     | 486 | GARCH         | GJR-GARCH         |         0.026443 |  0.931018 | 0.351844 |  0.391152 |  0.385183 | volatility | 1        |
| 399006  | volatility | sq     | 486 | GARCH         | Historical std    |        -0.539315 | -1.45441  | 0.145833 |  0.155712 |  0.117057 | volatility | 1        |
| 399006  | volatility | sq     | 486 | EGARCH        | GJR-GARCH         |        -0.0439   | -0.289791 | 0.771976 |  0.778224 |  0.748481 | volatility | 1        |
| 399006  | volatility | sq     | 486 | EGARCH        | Historical std    |        -0.609659 | -3.00931  | 0.002618 |  0.002763 |  0.001366 | volatility | 0.073315 |
| 399006  | volatility | sq     | 486 | GJR-GARCH     | Historical std    |        -0.565759 | -1.6452   | 0.099929 |  0.10632  |  0.072356 | volatility | 1        |
| 399006  | variance   | abs    | 486 | GARCH         | EGARCH            |         0.293921 |  1.63902  | 0.101208 |  0.171235 |  0.242131 | original   | 1        |
| 399006  | variance   | abs    | 486 | GARCH         | GJR-GARCH         |         0.060441 |  2.26274  | 0.023652 |  0.0643   |  0.120392 | original   | 1        |
| 399006  | variance   | abs    | 486 | GARCH         | Constant variance |        -0.487974 | -1.26385  | 0.206284 |  0.302805 |  0.380933 | original   | 1        |
| 399006  | variance   | abs    | 486 | EGARCH        | GJR-GARCH         |        -0.23348  | -1.49123  | 0.135901 |  0.211099 |  0.282365 | original   | 1        |
| 399006  | variance   | abs    | 486 | EGARCH        | Constant variance |        -0.781895 | -3.51645  | 0.000437 |  0.003851 |  0.0144   | original   | 0.028429 |
| 399006  | variance   | abs    | 486 | GJR-GARCH     | Constant variance |        -0.548415 | -1.50948  | 0.131176 |  0.21813  |  0.29362  | original   | 1        |
| 399006  | variance   | sq     | 486 | GARCH         | EGARCH            |        -9.04769  | -0.438227 | 0.661222 |  0.644829 |  0.588706 | original   | 1        |
| 399006  | variance   | sq     | 486 | GARCH         | GJR-GARCH         |        -1.46003  | -0.410135 | 0.681707 |  0.677343 |  0.638438 | original   | 1        |
| 399006  | variance   | sq     | 486 | GARCH         | Constant variance |       -24.9153   | -0.709295 | 0.478141 |  0.460585 |  0.400709 | original   | 1        |
| 399006  | variance   | sq     | 486 | EGARCH        | GJR-GARCH         |         7.58767  |  0.443562 | 0.65736  |  0.638277 |  0.5781   | original   | 1        |
| 399006  | variance   | sq     | 486 | EGARCH        | Constant variance |       -15.8676   | -1.0662   | 0.286335 |  0.276377 |  0.236586 | original   | 1        |
| 399006  | variance   | sq     | 486 | GJR-GARCH     | Constant variance |       -23.4553   | -0.742242 | 0.457941 |  0.438713 |  0.377575 | original   | 1        |
| 399006  | variance   | QLIKE  | 486 | GARCH         | EGARCH            |        -0.075901 | -0.91602  | 0.359657 |  0.376979 |  0.370372 | QLIKE      | 1        |
| 399006  | variance   | QLIKE  | 486 | GARCH         | GJR-GARCH         |        -0.003541 | -0.310319 | 0.756318 |  0.764009 |  0.766378 | QLIKE      | 1        |
| 399006  | variance   | QLIKE  | 486 | GARCH         | Constant variance |        -0.464382 | -2.06288  | 0.039124 |  0.039825 |  0.034916 | QLIKE      | 0.508611 |
| 399006  | variance   | QLIKE  | 486 | EGARCH        | GJR-GARCH         |         0.072361 |  1.00878  | 0.313079 |  0.330634 |  0.322034 | QLIKE      | 1        |
| 399006  | variance   | QLIKE  | 486 | EGARCH        | Constant variance |        -0.388481 | -2.51039  | 0.01206  |  0.00895  |  0.006093 | QLIKE      | 0.180896 |
| 399006  | variance   | QLIKE  | 486 | GJR-GARCH     | Constant variance |        -0.460841 | -2.13919  | 0.03242  |  0.032296 |  0.027463 | QLIKE      | 0.453882 |
| 000905  | return     | abs    | 486 | ARMA          | Constant mean     |         0.013679 |  1.59291  | 0.111181 |  0.112043 |  0.081955 | original   | 1        |
| 000905  | return     | abs    | 486 | ARMA          | Zero (RW)         |         0.013685 |  1.59241  | 0.111292 |  0.111761 |  0.080893 | original   | 1        |
| 000905  | return     | abs    | 486 | Constant mean | Zero (RW)         |         6e-06    |  0.027314 | 0.97821  |  0.978193 |  0.978847 | original   | 1        |
| 000905  | return     | sq     | 486 | ARMA          | Constant mean     |         0.016338 |  0.488897 | 0.624914 |  0.610343 |  0.569691 | original   | 1        |
| 000905  | return     | sq     | 486 | ARMA          | Zero (RW)         |         0.017245 |  0.519542 | 0.603383 |  0.587333 |  0.544073 | original   | 1        |
| 000905  | return     | sq     | 486 | Constant mean | Zero (RW)         |         0.000907 |  1.43745  | 0.150591 |  0.152812 |  0.134906 | original   | 1        |
| 000905  | volatility | abs    | 486 | GARCH         | EGARCH            |         0.007094 |  0.605021 | 0.545165 |  0.607411 |  0.651693 | volatility | 1        |
| 000905  | volatility | abs    | 486 | GARCH         | GJR-GARCH         |         0.011451 |  2.15236  | 0.031369 |  0.073567 |  0.129168 | volatility | 0.752857 |
| 000905  | volatility | abs    | 486 | GARCH         | Historical std    |        -0.263114 | -6.20221  | 0        |  1e-06    |  7.7e-05  | volatility | 0        |
| 000905  | volatility | abs    | 486 | EGARCH        | GJR-GARCH         |         0.004358 |  0.585741 | 0.558049 |  0.615026 |  0.658325 | volatility | 1        |
| 000905  | volatility | abs    | 486 | EGARCH        | Historical std    |        -0.270208 | -7.45595  | 0        |  0        |  4e-06    | volatility | 0        |
| 000905  | volatility | abs    | 486 | GJR-GARCH     | Historical std    |        -0.274565 | -7.07998  | 0        |  0        |  6e-06    | volatility | 0        |
| 000905  | volatility | sq     | 486 | GARCH         | EGARCH            |         0.022986 |  0.403421 | 0.686639 |  0.70291  |  0.692807 | volatility | 1        |
| 000905  | volatility | sq     | 486 | GARCH         | GJR-GARCH         |         0.02863  |  1.18296  | 0.236824 |  0.280058 |  0.289262 | volatility | 1        |
| 000905  | volatility | sq     | 486 | GARCH         | Historical std    |        -0.460813 | -3.63526  | 0.000278 |  0.000658 |  0.00154  | volatility | 0.008331 |
| 000905  | volatility | sq     | 486 | EGARCH        | GJR-GARCH         |         0.005644 |  0.168016 | 0.866571 |  0.870967 |  0.862178 | volatility | 1        |
| 000905  | volatility | sq     | 486 | EGARCH        | Historical std    |        -0.483799 | -5.81994  | 0        |  0        |  7e-06    | volatility | 0        |
| 000905  | volatility | sq     | 486 | GJR-GARCH     | Historical std    |        -0.489443 | -4.60388  | 4e-06    |  1.5e-05  |  7.5e-05  | volatility | 0.000141 |
| 000905  | variance   | abs    | 486 | GARCH         | EGARCH            |         0.064822 |  1.13872  | 0.254819 |  0.323035 |  0.370246 | original   | 1        |
| 000905  | variance   | abs    | 486 | GARCH         | GJR-GARCH         |         0.058377 |  2.28001  | 0.022607 |  0.05356  |  0.094206 | original   | 1        |
| 000905  | variance   | abs    | 486 | GARCH         | Constant variance |        -0.612766 | -3.87442  | 0.000107 |  0.001406 |  0.008608 | original   | 0.007054 |
| 000905  | variance   | abs    | 486 | EGARCH        | GJR-GARCH         |        -0.006445 | -0.192225 | 0.847566 |  0.865116 |  0.8744   | original   | 1        |
| 000905  | variance   | abs    | 486 | EGARCH        | Constant variance |        -0.677588 | -5.82819  | 0        |  2e-06    |  0.000169 | original   | 0        |
| 000905  | variance   | abs    | 486 | GJR-GARCH     | Constant variance |        -0.671143 | -4.8851   | 1e-06    |  5.6e-05  |  0.000952 | original   | 7.1e-05  |
| 000905  | variance   | sq     | 486 | GARCH         | EGARCH            |        -0.892614 | -0.345528 | 0.729697 |  0.722127 |  0.688903 | original   | 1        |
| 000905  | variance   | sq     | 486 | GARCH         | GJR-GARCH         |        -0.281892 | -0.258508 | 0.796015 |  0.794066 |  0.77163  | original   | 1        |
| 000905  | variance   | sq     | 486 | GARCH         | Constant variance |        -4.80628  | -1.11477  | 0.264949 |  0.236505 |  0.167884 | original   | 1        |
| 000905  | variance   | sq     | 486 | EGARCH        | GJR-GARCH         |         0.610722 |  0.407633 | 0.683543 |  0.670244 |  0.62836  | original   | 1        |
| 000905  | variance   | sq     | 486 | EGARCH        | Constant variance |        -3.91367  | -1.9795   | 0.04776  |  0.029213 |  0.00957  | original   | 1        |
| 000905  | variance   | sq     | 486 | GJR-GARCH     | Constant variance |        -4.52439  | -1.38047  | 0.167443 |  0.135735 |  0.078209 | original   | 1        |
| 000905  | variance   | QLIKE  | 486 | GARCH         | EGARCH            |        -0.028611 | -0.67249  | 0.501272 |  0.514885 |  0.515739 | QLIKE      | 1        |
| 000905  | variance   | QLIKE  | 486 | GARCH         | GJR-GARCH         |        -0.001938 | -0.116568 | 0.907202 |  0.911619 |  0.913712 | QLIKE      | 1        |
| 000905  | variance   | QLIKE  | 486 | GARCH         | Constant variance |        -0.379993 | -3.89711  | 9.7e-05  |  6.5e-05  |  3e-05    | QLIKE      | 0.001947 |
| 000905  | variance   | QLIKE  | 486 | EGARCH        | GJR-GARCH         |         0.026673 |  1.00455  | 0.315113 |  0.322788 |  0.315867 | QLIKE      | 1        |
| 000905  | variance   | QLIKE  | 486 | EGARCH        | Constant variance |        -0.351382 | -4.8155   | 1e-06    |  0        |  0        | QLIKE      | 3.5e-05  |
| 000905  | variance   | QLIKE  | 486 | GJR-GARCH     | Constant variance |        -0.378055 | -4.37864  | 1.2e-05  |  5e-06    |  1e-06    | QLIKE      | 0.000275 |
| 000852  | return     | abs    | 486 | ARMA          | Constant mean     |         0.0042   |  0.580651 | 0.561476 |  0.560628 |  0.573258 | original   | 1        |
| 000852  | return     | abs    | 486 | ARMA          | Zero (RW)         |         0.004202 |  0.585305 | 0.558343 |  0.556235 |  0.568835 | original   | 1        |
| 000852  | return     | abs    | 486 | Constant mean | Zero (RW)         |         2e-06    |  0.006576 | 0.994753 |  0.994464 |  0.994033 | original   | 1        |
| 000852  | return     | sq     | 486 | ARMA          | Constant mean     |        -0.018455 | -0.39016  | 0.696418 |  0.669323 |  0.645783 | original   | 1        |
| 000852  | return     | sq     | 486 | ARMA          | Zero (RW)         |        -0.017268 | -0.36978  | 0.711546 |  0.684596 |  0.661215 | original   | 1        |
| 000852  | return     | sq     | 486 | Constant mean | Zero (RW)         |         0.001187 |  0.969448 | 0.332322 |  0.326978 |  0.327761 | original   | 1        |
| 000852  | volatility | abs    | 486 | GARCH         | EGARCH            |         0.000683 |  0.064243 | 0.948777 |  0.955143 |  0.958461 | volatility | 1        |
| 000852  | volatility | abs    | 486 | GARCH         | GJR-GARCH         |         0.007875 |  2.20341  | 0.027566 |  0.057695 |  0.079303 | volatility | 0.689139 |
| 000852  | volatility | abs    | 486 | GARCH         | Historical std    |        -0.225968 | -4.96211  | 1e-06    |  4e-05    |  0.000905 | volatility | 2.6e-05  |
| 000852  | volatility | abs    | 486 | EGARCH        | GJR-GARCH         |         0.007191 |  0.862775 | 0.388261 |  0.450627 |  0.493582 | volatility | 1        |
| 000852  | volatility | abs    | 486 | EGARCH        | Historical std    |        -0.226651 | -5.5127   | 0        |  6e-06    |  0.000347 | volatility | 1e-06    |
| 000852  | volatility | abs    | 486 | GJR-GARCH     | Historical std    |        -0.233842 | -5.38583  | 0        |  7e-06    |  0.0003   | volatility | 3e-06    |
| 000852  | volatility | sq     | 486 | GARCH         | EGARCH            |         0.000919 |  0.014255 | 0.988627 |  0.988565 |  0.986747 | volatility | 1        |
| 000852  | volatility | sq     | 486 | GARCH         | GJR-GARCH         |         0.02276  |  1.2052   | 0.228126 |  0.257934 |  0.236362 | volatility | 1        |
| 000852  | volatility | sq     | 486 | GARCH         | Historical std    |        -0.459135 | -2.90031  | 0.003728 |  0.00409  |  0.004696 | volatility | 0.100654 |
| 000852  | volatility | sq     | 486 | EGARCH        | GJR-GARCH         |         0.021842 |  0.46469  | 0.642153 |  0.632228 |  0.568651 | volatility | 1        |
| 000852  | volatility | sq     | 486 | EGARCH        | Historical std    |        -0.460054 | -4.01476  | 6e-05    |  0.000102 |  0.000531 | volatility | 0.001845 |
| 000852  | volatility | sq     | 486 | GJR-GARCH     | Historical std    |        -0.481895 | -3.33095  | 0.000865 |  0.000855 |  0.001088 | volatility | 0.025099 |
| 000852  | variance   | abs    | 486 | GARCH         | EGARCH            |         0.048179 |  0.762146 | 0.445973 |  0.49888  |  0.522659 | original   | 1        |
| 000852  | variance   | abs    | 486 | GARCH         | GJR-GARCH         |         0.045233 |  2.25933  | 0.023863 |  0.050282 |  0.068064 | original   | 1        |
| 000852  | variance   | abs    | 486 | GARCH         | Constant variance |        -0.547636 | -2.87399  | 0.004053 |  0.013791 |  0.037059 | original   | 0.251302 |
| 000852  | variance   | abs    | 486 | EGARCH        | GJR-GARCH         |        -0.002946 | -0.063095 | 0.949691 |  0.954958 |  0.957434 | original   | 1        |
| 000852  | variance   | abs    | 486 | EGARCH        | Constant variance |        -0.595815 | -3.96548  | 7.3e-05  |  0.000662 |  0.005383 | original   | 0.004908 |
| 000852  | variance   | abs    | 486 | GJR-GARCH     | Constant variance |        -0.592869 | -3.36166  | 0.000775 |  0.003696 |  0.0141   | original   | 0.049584 |
| 000852  | variance   | sq     | 486 | GARCH         | EGARCH            |        -1.5189   | -0.390241 | 0.696358 |  0.679003 |  0.630704 | original   | 1        |
| 000852  | variance   | sq     | 486 | GARCH         | GJR-GARCH         |        -0.041271 | -0.037108 | 0.970399 |  0.969912 |  0.966016 | original   | 1        |
| 000852  | variance   | sq     | 486 | GARCH         | Constant variance |        -7.45614  | -1.10447  | 0.26939  |  0.234849 |  0.165085 | original   | 1        |
| 000852  | variance   | sq     | 486 | EGARCH        | GJR-GARCH         |         1.47763  |  0.526527 | 0.598522 |  0.570093 |  0.505525 | original   | 1        |
| 000852  | variance   | sq     | 486 | EGARCH        | Constant variance |        -5.93724  | -1.68734  | 0.091538 |  0.06742  |  0.039337 | original   | 1        |
| 000852  | variance   | sq     | 486 | GJR-GARCH     | Constant variance |        -7.41487  | -1.27059  | 0.203875 |  0.168107 |  0.108167 | original   | 1        |
| 000852  | variance   | QLIKE  | 486 | GARCH         | EGARCH            |        -0.030223 | -0.782721 | 0.433791 |  0.440364 |  0.433697 | QLIKE      | 1        |
| 000852  | variance   | QLIKE  | 486 | GARCH         | GJR-GARCH         |        -0.000965 | -0.088351 | 0.929598 |  0.932641 |  0.933218 | QLIKE      | 1        |
| 000852  | variance   | QLIKE  | 486 | GARCH         | Constant variance |        -0.352969 | -3.45966  | 0.000541 |  0.00047  |  0.000243 | QLIKE      | 0.008654 |
| 000852  | variance   | QLIKE  | 486 | EGARCH        | GJR-GARCH         |         0.029258 |  1.03303  | 0.301592 |  0.300212 |  0.287911 | QLIKE      | 1        |
| 000852  | variance   | QLIKE  | 486 | EGARCH        | Constant variance |        -0.322746 | -4.1651   | 3.1e-05  |  2e-05    |  1.3e-05  | QLIKE      | 0.000685 |
| 000852  | variance   | QLIKE  | 486 | GJR-GARCH     | Constant variance |        -0.352005 | -3.70342  | 0.000213 |  0.000156 |  6.7e-05  | QLIKE      | 0.003829 |
| Pooled  | return     | abs    | 486 | ARMA          | Constant mean     |         0.010049 |  1.78232  | 0.074697 |  0.080069 |  0.063934 | pooled     | 1        |
| Pooled  | return     | abs    | 486 | ARMA          | Zero (RW)         |         0.010669 |  1.88496  | 0.059436 |  0.063993 |  0.050077 | pooled     | 1        |
| Pooled  | return     | abs    | 486 | Constant mean | Zero (RW)         |         0.00062  |  2.35142  | 0.018702 |  0.023457 |  0.016786 | pooled     | 0.44885  |
| Pooled  | return     | sq     | 486 | ARMA          | Constant mean     |         0.011869 |  0.327074 | 0.743612 |  0.728416 |  0.691514 | pooled     | 1        |
| Pooled  | return     | sq     | 486 | ARMA          | Zero (RW)         |         0.01319  |  0.363025 | 0.716586 |  0.698941 |  0.658062 | pooled     | 1        |
| Pooled  | return     | sq     | 486 | Constant mean | Zero (RW)         |         0.001321 |  1.80171  | 0.071591 |  0.056426 |  0.035876 | pooled     | 1        |
| Pooled  | variance   | QLIKE  | 486 | GARCH         | EGARCH            |        -0.045015 | -0.917802 | 0.358722 |  0.372537 |  0.364728 | pooled     | 1        |
| Pooled  | variance   | QLIKE  | 486 | GARCH         | GJR-GARCH         |        -0.003494 | -0.274868 | 0.783418 |  0.789631 |  0.791598 | pooled     | 1        |
| Pooled  | variance   | QLIKE  | 486 | GARCH         | Constant variance |        -0.389729 | -3.10614  | 0.001895 |  0.001307 |  0.000609 | pooled     | 0.053074 |
| Pooled  | variance   | QLIKE  | 486 | EGARCH        | GJR-GARCH         |         0.041521 |  1.1351   | 0.256333 |  0.269645 |  0.257962 | pooled     | 1        |
| Pooled  | variance   | QLIKE  | 486 | EGARCH        | Constant variance |        -0.344714 | -3.94067  | 8.1e-05  |  1.6e-05  |  2e-06    | pooled     | 0.002519 |
| Pooled  | variance   | QLIKE  | 486 | GJR-GARCH     | Constant variance |        -0.386235 | -3.34937  | 0.00081  |  0.00045  |  0.000154 | pooled     | 0.024298 |
| Pooled  | variance   | abs    | 486 | GARCH         | EGARCH            |         0.105283 |  1.30021  | 0.193528 |  0.269149 |  0.32938  | pooled     | 1        |
| Pooled  | variance   | abs    | 486 | GARCH         | GJR-GARCH         |         0.043388 |  2.20653  | 0.027347 |  0.061688 |  0.099908 | pooled     | 0.62898  |
| Pooled  | variance   | abs    | 486 | GARCH         | Constant variance |        -0.546403 | -2.70466  | 0.006837 |  0.026916 |  0.062946 | pooled     | 0.177772 |
| Pooled  | variance   | abs    | 486 | EGARCH        | GJR-GARCH         |        -0.061895 | -0.97206  | 0.331021 |  0.409102 |  0.466798 | pooled     | 1        |
| Pooled  | variance   | abs    | 486 | EGARCH        | Constant variance |        -0.651685 | -4.93414  | 1e-06    |  5.8e-05  |  0.000992 | pooled     | 2.7e-05  |
| Pooled  | variance   | abs    | 486 | GJR-GARCH     | Constant variance |        -0.58979  | -3.18175  | 0.001464 |  0.009334 |  0.029167 | pooled     | 0.042452 |
| Pooled  | variance   | sq     | 486 | GARCH         | EGARCH            |        -3.02082  | -0.426992 | 0.669385 |  0.653762 |  0.599977 | pooled     | 1        |
| Pooled  | variance   | sq     | 486 | GARCH         | GJR-GARCH         |        -0.547127 | -0.349344 | 0.726831 |  0.723131 |  0.689684 | pooled     | 1        |
| Pooled  | variance   | sq     | 486 | GARCH         | Constant variance |        -9.98267  | -0.824632 | 0.40958  |  0.388241 |  0.322235 | pooled     | 1        |
| Pooled  | variance   | sq     | 486 | EGARCH        | GJR-GARCH         |         2.4737   |  0.448252 | 0.653971 |  0.634323 |  0.573935 | pooled     | 1        |
| Pooled  | variance   | sq     | 486 | EGARCH        | Constant variance |        -6.96184  | -1.33792  | 0.180923 |  0.163524 |  0.120495 | pooled     | 1        |
| Pooled  | variance   | sq     | 486 | GJR-GARCH     | Constant variance |        -9.43554  | -0.892938 | 0.37189  |  0.347793 |  0.28027  | pooled     | 1        |
| Pooled  | volatility | abs    | 486 | GARCH         | EGARCH            |         0.004724 |  0.401597 | 0.68798  |  0.733505 |  0.762678 | pooled     | 1        |
| Pooled  | volatility | abs    | 486 | GARCH         | GJR-GARCH         |         0.007052 |  2.01569  | 0.043832 |  0.092092 |  0.146766 | pooled     | 0.964307 |
| Pooled  | volatility | abs    | 486 | GARCH         | Historical std    |        -0.252178 | -5.97017  | 0        |  2e-06    |  0.000102 | pooled     | 0        |
| Pooled  | volatility | abs    | 486 | EGARCH        | GJR-GARCH         |         0.002328 |  0.259984 | 0.794876 |  0.825231 |  0.844505 | pooled     | 1        |
| Pooled  | volatility | abs    | 486 | EGARCH        | Historical std    |        -0.256902 | -7.60323  | 0        |  0        |  1e-06    | pooled     | 0        |
| Pooled  | volatility | abs    | 486 | GJR-GARCH     | Historical std    |        -0.25923  | -6.52288  | 0        |  0        |  2.2e-05  | pooled     | 0        |
| Pooled  | volatility | sq     | 486 | GARCH         | EGARCH            |         0.021184 |  0.255888 | 0.798037 |  0.803926 |  0.780227 | pooled     | 1        |
| Pooled  | volatility | sq     | 486 | GARCH         | GJR-GARCH         |         0.018967 |  0.919175 | 0.358004 |  0.390902 |  0.373749 | pooled     | 1        |
| Pooled  | volatility | sq     | 486 | GARCH         | Historical std    |        -0.461282 | -2.56377  | 0.010354 |  0.012962 |  0.0097   | pooled     | 0.258856 |
| Pooled  | volatility | sq     | 486 | EGARCH        | GJR-GARCH         |        -0.002217 | -0.035239 | 0.971889 |  0.972474 |  0.968449 | pooled     | 1        |
| Pooled  | volatility | sq     | 486 | EGARCH        | Historical std    |        -0.482466 | -4.55888  | 5e-06    |  1e-05    |  2.5e-05  | pooled     | 0.000165 |
| Pooled  | volatility | sq     | 486 | GJR-GARCH     | Historical std    |        -0.480249 | -2.98049  | 0.002878 |  0.003677 |  0.002558 | pooled     | 0.077703 |