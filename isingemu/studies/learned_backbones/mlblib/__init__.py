"""Learned-backbone baselines for the matched comparison and the temperature protocols. Puts the matched-comparison,
temperature-gradient and driven-protocol study folders on sys.path (read-only imports)."""
import isingemu

isingemu.use('learned_backbones')
HERE = isingemu.path('studies/learned_backbones')
NEXT = isingemu.ROOT
H2H = isingemu.path('studies/matched_comparison')
PROTO = isingemu.path('studies/driven_protocols')
