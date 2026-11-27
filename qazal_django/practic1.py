import pyqtgraph as pg

app = pg.mkQApp('test 1')

data = [3, 1, 2]
pg.plot(y=data)

app.exec()