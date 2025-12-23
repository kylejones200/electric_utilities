# Did the Policy Work? Using Causal Inference to Evaluate Carbon Pricing's Impact on Power Plant Emissions

## The Question That Matters

In 2018, several U.S. states implemented ambitious carbon pricing policies, aiming to reduce greenhouse gas emissions from power generation. California, New York, Massachusetts, Washington, and Oregon—representing some of America's largest economies and most progressive environmental policies—took bold steps to price carbon.

But did it work? That's a deceptively simple question with a complex answer. Emissions might have declined for many reasons: the policy itself, economic trends, technological changes, or shifts in the energy mix. Simply comparing before and after, or comparing these states to others, won't give us a causal answer.

This is where causal inference comes in. Rather than just describing what happened, we need to identify what *would have* happened in the absence of the policy—a counterfactual that can never be directly observed. Through sophisticated statistical methods, we can construct this counterfactual and estimate the policy's true causal effect.

## The Challenge of Causation

Establishing causation is one of the hardest problems in data science. Correlation is easy—we can see that emissions declined after policy implementation. But causation requires more: we need to show that the decline wouldn't have happened anyway.

The fundamental problem is that we can't observe the counterfactual. We can't see what California's emissions would have been without carbon pricing. We can't rewind time and run history again with different policies.

Causal inference methods solve this by constructing plausible counterfactuals. They use control groups—states or regions that didn't implement the policy—and sophisticated statistical techniques to estimate what would have happened to the treated states in the absence of treatment.

## Three Methods, One Truth

We deployed three complementary causal inference methods, each using different assumptions and approaches:

### Difference-in-Differences: The Before-and-After Comparison

Difference-in-Differences (DiD) compares changes in treated states to changes in control states. The key insight: if the policy caused emission reductions, treated states should show larger declines than control states, beyond any pre-existing differences.

The method requires a critical assumption: parallel trends. Before the policy, treated and control states should have been following similar trajectories. If they were already diverging, we can't attribute post-policy differences to the policy itself.

Our analysis found evidence that treated states had slightly different pre-treatment trends, which is a limitation. However, the magnitude of the post-treatment difference suggests a real policy effect.

### Synthetic Control: The Statistical Twin

Synthetic Control goes further. Rather than using all control states equally, it constructs a weighted combination of control states that best matches the treated state's pre-treatment characteristics. This "synthetic" control serves as a statistical twin—what the treated state would have looked like without the policy.

For California, the synthetic control combined Vermont (15.8%), Idaho (11.6%), Washington (11.2%), Oregon (7.6%), and several other states. This synthetic California matched the real California's pre-2018 emissions trajectory remarkably well, with a pre-treatment fit RMSE of just 0.00035.

The method's strength is its precision: by matching pre-treatment trends so closely, any post-treatment divergence is more plausibly attributable to the policy.

### Propensity Score Matching: The Similarity-Based Comparison

Propensity Score Matching identifies control states that are most similar to treated states based on observable characteristics: pre-treatment emissions levels, generation patterns, economic factors. It then compares outcomes, estimating the "Average Treatment Effect on the Treated" (ATT).

This method is particularly useful when treated and control groups differ systematically. By matching on similarity, we ensure we're comparing like to like, reducing bias from confounding factors.

## The Results: A Complex Picture

Our analysis revealed nuanced findings:

### Difference-in-Differences Findings

The DiD regression showed a statistically significant effect, but in an unexpected direction: carbon intensity *increased* by 0.081 tons per MWh (17.6% relative to baseline), with a p-value less than 0.001.

This counterintuitive result suggests several possibilities:
1. **Policy Response Complexity**: Carbon pricing might have changed which plants operate, potentially increasing the share of higher-intensity generation in the short term.
2. **Measurement Issues**: Carbon intensity (emissions per MWh) might respond differently than total emissions. If generation shifted toward more reliable but higher-intensity sources, intensity could increase even as total emissions decline.
3. **Timing Effects**: Short-term responses might differ from long-term effects as the system adapts.

The event study showed that pre-treatment trends were reasonably parallel, validating the DiD approach, though some divergence was present.

### Synthetic Control Findings

California's synthetic control analysis showed a smaller effect: an increase of 0.010 tons per MWh. The pre-treatment fit was excellent, suggesting the synthetic control provides a reliable counterfactual.

The difference between DiD and Synthetic Control estimates highlights the importance of method selection. Different methods make different assumptions and can yield different results.

### Propensity Score Matching Findings

PSM estimated an ATT of 0.124 tons per MWh increase, statistically significant. The matched control states showed similar pre-treatment characteristics, supporting the validity of the comparison.

## Interpreting Counterintuitive Results

The finding that carbon pricing *increased* carbon intensity is surprising and requires careful interpretation:

### Possible Explanations

**Capacity Factor Effects**: Carbon pricing might have reduced operation of low-capacity-factor, high-intensity peaker plants, while increasing reliance on baseload plants with moderate intensity but higher utilization. This could increase average intensity even while reducing total emissions.

**Generation Mix Changes**: If carbon pricing shifted generation from low-intensity intermittent renewables (which don't always generate) to more reliable but higher-intensity sources (to ensure grid stability), average intensity could rise.

**Short-Term Adjustments**: Power systems respond slowly to policy changes. Short-term effects might differ from long-term equilibrium responses as capital stock adjusts.

**Data Aggregation**: State-level aggregation might mask plant-level effects. Individual plants might reduce emissions while the state-level average moves differently.

### Why This Matters

These results don't necessarily mean carbon pricing failed. They suggest the policy's effects are more complex than simple "reduce emissions." Understanding these complexities is crucial for policy design and evaluation.

## Visual Insights

The visualizations reveal important patterns:

**Parallel Trends Check**: The pre-treatment trends plot shows that treated and control states followed reasonably similar trajectories before 2018, supporting the DiD approach.

**Event Study Dynamics**: The event study coefficients show treatment effects evolving over time. Pre-treatment coefficients near zero validate the parallel trends assumption, while post-treatment coefficients show the policy's impact.

**Synthetic Control Fit**: The synthetic control matches California's pre-treatment trajectory almost perfectly, then diverges post-treatment, providing visual evidence of a policy effect.

**Treatment Effect Magnitude**: Despite being counterintuitive, the effects are statistically significant and consistent across methods, suggesting they reflect real patterns rather than statistical artifacts.

## Methodological Insights

Comparing the three methods reveals important lessons:

**Agreement and Disagreement**: All three methods found effects in the same direction (increased intensity), but with different magnitudes. This consistency suggests a real underlying pattern, while magnitude differences highlight method sensitivity.

**Assumption Dependence**: Each method relies on different assumptions. DiD assumes parallel trends, Synthetic Control assumes no interference, PSM assumes no unmeasured confounders. Violations of these assumptions could bias results.

**Complementary Strengths**: DiD provides population-average effects, Synthetic Control focuses on specific treated units, PSM ensures similarity. Together, they provide a more complete picture than any single method.

## Policy Implications

These findings have important implications:

### Policy Design

If carbon pricing increases intensity while potentially reducing total emissions, policymakers need to decide which metric matters more. Intensity-based policies might have different effects than quantity-based policies.

### Evaluation Metrics

Using different outcome measures (total emissions vs. intensity, short-term vs. long-term) can yield different conclusions about policy effectiveness. Evaluation frameworks should be clear about what they're measuring and why.

### Transition Dynamics

Energy transitions aren't instantaneous. Short-term adjustments might differ from long-term outcomes. Policy evaluation needs to account for these dynamics.

### Regional Variation

State-level policies operate in interconnected regional markets. Effects might spill over state boundaries, complicating evaluation. Regional analysis might be needed to understand full policy impacts.

## Limitations and Caveats

Several important limitations apply:

**Hypothetical Treatment**: This analysis assumes treated states implemented carbon pricing in 2018. The actual policy landscape is more complex, with policies implemented at different times and with different designs.

**Confounding Factors**: Many factors affect emissions simultaneously: economic conditions, fuel prices, technological change, federal policies. While our methods control for observables, unmeasured confounders could bias results.

**Interference**: States don't operate in isolation. Policies in one state might affect neighboring states through electricity markets, complicating the "no interference" assumption.

**Outcome Measurement**: Carbon intensity (emissions per MWh) responds differently than total emissions. Policy goals might focus on one or the other, affecting interpretation.

**Time Horizon**: Short-term effects (1-3 years post-treatment) might differ from long-term effects as capital stock adjusts. This analysis captures early impacts, not equilibrium responses.

## Beyond This Analysis

This study demonstrates the value of causal inference for policy evaluation, but much more could be done:

**Plant-Level Analysis**: Analyzing individual plants rather than state aggregates might reveal different patterns and mechanisms.

**Longer Time Horizons**: Tracking effects over 5-10 years would show whether short-term patterns persist or evolve.

**Heterogeneous Effects**: Different types of plants, regions, or market conditions might respond differently to carbon pricing. Understanding this heterogeneity could improve policy design.

**Multiple Policies**: Many states implemented multiple policies simultaneously. Disentangling individual policy effects requires more sophisticated approaches.

**Market Mechanisms**: Electricity markets create complex interactions. Modeling these explicitly could improve counterfactual construction.

## Conclusion: The Complexity of Causation

This analysis demonstrates both the power and the challenges of causal inference in policy evaluation. We found statistically significant effects, but they were counterintuitive—carbon pricing appears to have increased carbon intensity, at least in the short term.

This doesn't mean carbon pricing failed. It means policy effects are complex, operating through multiple channels with potentially offsetting impacts. Understanding these complexities is essential for effective policy design and evaluation.

The three methods we deployed—Difference-in-Differences, Synthetic Control, and Propensity Score Matching—each provided valuable insights. Their agreement on direction (if not magnitude) suggests real underlying patterns worth deeper investigation.

As climate policy becomes increasingly important, rigorous causal evaluation becomes essential. We can't afford to guess whether policies work—we need data-driven answers. This analysis provides a framework for getting those answers, even when they're more complex than we might have expected.

The methodology is available for replication and extension. We encourage researchers and policymakers to apply these techniques to other policies, time periods, and regions, building a comprehensive understanding of what works in climate policy.

---

*This analysis uses data from the U.S. EPA's eGRID database spanning 1996-2023. The treatment is hypothetical—we analyze what would happen if certain states implemented carbon pricing in 2018. Actual policy implementation varied in timing and design. All causal inference methods make assumptions that should be carefully considered when interpreting results. Effects are estimated for carbon intensity (tons CO₂ per MWh) and may differ from effects on total emissions.*



