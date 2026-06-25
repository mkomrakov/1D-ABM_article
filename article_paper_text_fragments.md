# Paper-ready text fragments

## English

### Model description
The model is an order-driven agent-based market with one risky asset and a two-sided limit order book. The `ExchangeAgent` stores bid and ask orders, matches aggressive limit orders and market orders against the opposite side of the book, and defines the market price as the midpoint between the best bid and best ask. Heterogeneous traders include random traders, fundamentalists, chartists, universalists, and market makers. The original code records prices, bid-ask spreads, order-book order counts, dividends, agent equity, cash, assets, type, and sentiment.

### Shock implementation
The original repository implements absolute market price shocks, liquidity shocks, fundamental dividend shocks, information shocks, transaction-cost shocks, and market-maker entry/exit events. Percentage cascade shocks are not implemented in the original model. For the article tables, `article_analysis.py` implements a transparent relative book-price cascade: at the first shock date, it stores the market midpoint and applies K additive shifts equal to `amplitude * first_shock_price`, preserving the total additive amplitude such as 5 x -4% = -20%.

### Experimental design
The article scenarios use 30 seeds per main scenario, a shock onset at t=100, a 40-iteration pre-shock baseline, and recovery windows requiring 3, 5, or 10 consecutive observations inside the baseline band. The main comparison is a single -20% price-book shock versus five -4% shocks with DeltaT=10. Additional scenarios vary DeltaT over 5, 10, 20, and 40 for 5 x -4% and 20 x -1% cascades.

### Statistical analysis
Pairwise comparisons use Welch t-tests, Mann-Whitney U tests, Cohen's d, Cliff's delta, and bootstrap 95% confidence intervals for mean differences. Multi-group DeltaT comparisons use one-way ANOVA and Kruskal-Wallis tests. Tests involving beta, R, theta, and failed fractions are not computed because the repository does not implement a contagion or failure layer.

### Results
For the generated article runs, mean max drawdown is 0.2211 in the single -20% scenario and 0.2035 in the 5 x -4%, DeltaT=10 scenario. Mean recovery time is 123.2500 and 146.2174, respectively, using the baseline five-consecutive-observation criterion. Exact p-values, confidence intervals, and effect sizes are reported in `article_statistical_tests.csv`.

### Robustness checks
Robustness checks vary the recovery-window requirement over 3, 5, and 10 observations and rerun the 5 x -4%, DeltaT=10 cascade with 0, 1, and 3 market makers. Theta and beta/R robustness checks are reported as not implemented, because the corresponding mechanisms are absent from the repository.

### Limitations
The repository does not contain a grid/network contagion layer, failure thresholds, liquidation/removal of failed agents, or the requested beta/R/theta experiments. Order-book depth is measured as the number of resting orders, not total displayed quantity by price level. Percentage cascade shocks in the article tables are implemented in a new reproducibility script rather than in the original event module.

## Russian

### Описание модели
Модель является order-driven агентной моделью рынка с одним рискованным активом и двусторонней книгой лимитных заявок. `ExchangeAgent` хранит bid- и ask-заявки, исполняет агрессивные лимитные и рыночные заявки против противоположной стороны книги и определяет цену как midpoint между лучшим bid и лучшим ask. В модели есть случайные трейдеры, фундаменталисты, чартисты, универсалисты и маркетмейкеры. Исходный код записывает цены, bid-ask spread, число заявок в книге, дивиденды, equity, cash, assets, типы агентов и настроение чартистов.

### Реализация шоков
В исходном репозитории реализованы абсолютные ценовые шоки, шоки ликвидности, фундаментальные дивидендные шоки, информационные шоки, шоки транзакционных издержек, а также вход и выход маркетмейкера. Процентные каскадные шоки в исходной модели отсутствуют. Для таблиц статьи `article_analysis.py` задаёт воспроизводимую надстройку: в момент первого шока фиксируется midpoint, после чего каждое событие сдвигает книгу на `amplitude * first_shock_price`, поэтому суммарная амплитуда 5 x -4% сохраняется как -20%.

### Дизайн экспериментов
В основных сценариях используется 30 seed-прогонов, момент начала шока t=100, предшоковое окно 40 итераций и критерии восстановления на 3, 5 и 10 последовательных наблюдениях внутри базового диапазона. Основное сравнение: один шок -20% против пяти шоков по -4% с DeltaT=10. Также варьируется DeltaT = 5, 10, 20, 40 для каскадов 5 x -4% и 20 x -1%.

### Статистический анализ
Для парных сравнений используются Welch t-test, Mann-Whitney U test, Cohen's d, Cliff's delta и bootstrap 95% confidence intervals для разности средних. Для многоуровневого сравнения DeltaT используются one-way ANOVA и Kruskal-Wallis. Тесты по beta, R, theta и failed fractions не вычисляются, потому что в репозитории нет слоя contagion/failure.

### Результаты
В сгенерированных прогонах средний max drawdown равен 0.2211 для одиночного шока -20% и 0.2035 для каскада 5 x -4%, DeltaT=10. Среднее recovery time равно 123.2500 и 146.2174 соответственно при базовом критерии из пяти последовательных наблюдений. Точные p-values, confidence intervals и effect sizes находятся в `article_statistical_tests.csv`.

### Robustness checks
Проверки устойчивости варьируют recovery window = 3, 5, 10 и число маркетмейкеров 0, 1, 3 для каскада 5 x -4%, DeltaT=10. Проверки по theta и beta/R зафиксированы как невыполнимые на текущем коде, потому что соответствующие механизмы отсутствуют.

### Ограничения
В репозитории нет сетевого слоя заражения, индивидуальных порогов отказа, ликвидации или удаления failed agents, а также экспериментов beta/R/theta. Глубина книги измеряется как число resting orders, а не как суммарный объём по уровням цены. Процентные каскадные шоки для таблиц статьи реализованы в новом воспроизводимом скрипте, а не в исходном модуле событий.
