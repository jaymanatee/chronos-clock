"""The internal clock of a forecasting foundation model (Chronos-Bolt).

Modules
-------
model       load the model, capture the residual stream, edit it mid-forward-pass
synthetic   synthetic series with a known daily and weekly phase
data        French electricity load (RTE éCO2mix), calendar phases, windows, holidays
probes      linear probes for a phase, and their scores
geometry    phase planes, rotations, persistent homology of (hour, day) cells
steering    calendar labels, (day, hour) cell means, day-shift edits, forecast phase
"""
