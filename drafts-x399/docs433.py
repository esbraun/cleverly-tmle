def sub(p,a,b):
    s=open(p).read(); assert s.count(a)==1,(p,a[:50],s.count(a)); open(p,"w").write(s.replace(a,b))
E="docs/technical-reference/evidence.md"
sub(E,'''signed fold changes and paired sampling error. The proposed X433 study
in `tests/studies/x433.md` separates coverage and widths with no focal
response from those with observed or mixed outcomes. Results are pending.
''','''signed fold changes and paired sampling error. The
[registered study](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/x433.md)
draws 4,800 samples of 2,000 rows for each setting. All 18 checks pass.

| Setting | PAR | PAR, nobody in the small group responds | PAF | PAF, nobody responds |
| --- | ---: | ---: | ---: | ---: |
| `extrap`, five stacked folds | 99.9% | 100.0% | 99.4% | 100.0% |
| `extrap`, in sample | 99.4% | 100.0% | 99.3% | 100.0% |
| `small12`, five stacked folds, tilt −1 | 97.2% | 96.8% | 95.9% | 95.7% |
| `small12`, in sample | 95.2% | 95.6% | 94.4% | 94.4% |
| `small8`, in sample, no check | 94.4% | 94.3% | 93.7% | 93.4% |

Without the allowance, samples with no responder cover 83.8% (PAR, `small12`) and 91.4% (PAF, `extrap`).
In `extrap` the median PAF interval of such samples is 2.7 wide, too wide to tell benefit from harm.
''')
R="docs/development/releases.md"; a="The fast longitudinal bootstrap now works"
sub(R,a,'''For independent rows, intervals of binary attributable risks and fractions now also allow for
sampling error when nobody in a group has an observed outcome. Point estimates stay the same. In one
setting coverage of such samples rose from 84% to 96% for the risk and from 87% to 94% for the
fraction, and the median fraction interval is 1.2 times as wide. See the
[evidence](../technical-reference/evidence.md#where-the-repeated-sampling-evidence-lives).

'''+a)
