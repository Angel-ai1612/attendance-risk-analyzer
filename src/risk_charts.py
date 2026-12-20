"""Charts shared by the attendance dashboard."""

import plotly.graph_objects as go


RISK_COLORS = {
    "High Risk": "#EF4444",
    "Warning": "#F59E0B",
    "Safe": "#10B981",
}


def risk_distribution_chart(risk_counts):
    """Keep slice colors tied to risk labels regardless of frequency order."""
    labels = list(risk_counts.index)
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=risk_counts.values,
        hole=0.4,
        marker=dict(colors=[RISK_COLORS[label] for label in labels]),
        textinfo="label+percent",
        textfont=dict(size=14),
    )])
    fig.update_layout(
        showlegend=True,
        height=350,
        margin=dict(t=20, b=20, l=20, r=20),
    )
    return fig
