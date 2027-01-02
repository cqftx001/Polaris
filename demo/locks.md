# Transactions in InnoDB

## Reading: MVCC

Every row keeps older versions of itself in the undo log. With the two levels below, a normal SELECT
reads through a read view, which lists the transactions that were not committed when it was made.
Versions written by those are skipped, so a reader never sees what others have not committed yet,
and never waits for a writer.

With READ COMMITTED every SELECT makes a new read view. With REPEATABLE READ the first one is kept
until the end of the transaction.

## Writing: locks

UPDATE, DELETE and SELECT ... FOR UPDATE read the newest version and lock it. With REPEATABLE READ
InnoDB also locks the gap in front of the row (a next-key lock), unless a unique index finds exactly
one row, so nobody can insert a row that the transaction would see as a phantom.

Two transactions that take the same locks in a different order can wait for each other. InnoDB
notices the deadlock and rolls one of them back.
