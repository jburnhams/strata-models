"""models.capabilities and roles.needs, min_context, pinned: roles matched to models by capability

Revision ID: 7d1a3b5c9e68
Revises: 6c8e0f2a4b57
Create Date: 2026-12-15 11:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "7d1a3b5c9e68"
down_revision: Union[str, Sequence[str], None] = "6c8e0f2a4b57"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("models", sa.Column("capabilities", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("roles", sa.Column("needs", sa.JSON(), nullable=False, server_default="[]"))
    op.add_column("roles", sa.Column("min_context", sa.Integer(), nullable=True))
    op.add_column("roles", sa.Column("pinned", sa.Boolean(), nullable=False, server_default=sa.false()))
    # the models declare no default for the lists (the app always writes them): drop the one that filled the existing rows
    with op.batch_alter_table("models") as b:
        b.alter_column("capabilities", existing_type=sa.JSON(), existing_nullable=False, server_default=None)
    with op.batch_alter_table("roles") as b:
        b.alter_column("needs", existing_type=sa.JSON(), existing_nullable=False, server_default=None)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("roles", "pinned")
    op.drop_column("roles", "min_context")
    op.drop_column("roles", "needs")
    op.drop_column("models", "capabilities")
