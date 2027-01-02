def sub(p,a,b):
    s=open(p).read(); assert s.count(a)==1,(p,a[:50],s.count(a)); open(p,"w").write(s.replace(a,b))
def cut(p,a,b,t):
    s=open(p).read(); assert s.count(a)==1,(a,s.count(a)); i=s.index(a); j=s.index(b,i); open(p,"w").write(s[:i]+t+s[j:])
E="docs/technical-reference/evidence.md"
cut(E,"In a preliminary screen of 1,360 samples with shared treatment","### Implementation studies",'''The [registered study](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/x428.md) draws
4,000 samples of 2,000 rows in clusters for each setting, and 12,000 for `small12`. All 31 checks pass.

| Setting, rows in clusters of four | PAR | PAF |
| --- | ---: | ---: |
| `ordinary`: 65% of the small group responds | 94.6% | 94.4% |
| `few`: about two treated responders | 99.2% | 96.6% |
| `reference`: about two untreated responders | 100.0% | 99.6% |
| `few`, four identical rows in a cluster | 99.9% | 99.4% |
| `few`, jackknife variance over 40 groups | 99.0% | 97.0% |
| `extrap`, five stacked folds | 99.6% | 99.1% |
| `small12`: 1.2% of people, 2% of them respond | 95.2% | 93.7% |

Without the allowance the same settings cover 28% to 81%, apart from `ordinary` and `small12`.

One more setting shares treatment, covariate and response within each cluster, but not the outcome. Over all
4,000 samples the PAR covers 91.4% (99% interval 90.2% to 92.5%) and the PAF 91.5% (90.3% to 92.6%),
against 21.5% and 28.4% without the allowance. The average hides two cases:

| Outcomes seen in the small group | Samples | PAR | PAF |
| --- | ---: | ---: | ---: |
| none, or all the same | 2,939 | 100.0% | 100.0% |
| both | 1,061 | 67.7% | 68.1% |

Only the first line decides the check. When a small group shows both outcomes, no extra width applies.
The PAF also covers 89.8% of such samples in `few`, and 4 of 24 in `extrap`.

With poor overlap in 200 clusters of ten, 89% of the PAR and 84% of the PAF intervals widen. Their
median width is 1.35 and 1.32 times the earlier one.

''')
R="docs/development/releases.md"; a="The fast longitudinal bootstrap now works"
sub(R,a,'''Intervals of binary population attributable risks and fractions now widen for clustered data when few
clusters in a group have an observed outcome. Point estimates stay the same. With poor overlap
a typical interval is about 1.3 times as wide. A small group that shows both outcomes gets no extra width, and its
interval can cover as little as 68% of the time. Check response counts by treatment and covariate group. See the
[results](../technical-reference/evidence.md#clustered-attributable-effects).

'''+a)
